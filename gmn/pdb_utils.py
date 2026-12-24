# ==============================================================================
# pdb_utils.py
# ==============================================================================

"""Utilities for downloading AlphaFold structures and converting them to graphs."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
from datetime import datetime, timezone
import threading

import requests
import numpy as np
import torch
from Bio.PDB import PDBParser, is_aa
from Bio.Data.PDBData import protein_letters_3to1
from scipy.spatial.distance import cdist
from torch_geometric.data import Data 

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA)}
_download_sessions = threading.local()


class AlphaFoldRateLimitError(RuntimeError):
    """Stop bulk retrieval rather than trying alternate URLs on HTTP 429."""

    def __init__(self, url, retry_after):
        self.retry_after = retry_after
        super().__init__(f"AlphaFold HTTP 429 at {url}; Retry-After={retry_after or 'unspecified'}")


# ---------------------- I/O helpers ---------------------- #
def download_alphafold(pid: str, outdir: Path) -> Path:
    """Download AlphaFold-predicted structure for *pid* (if absent)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fp = outdir / f"{pid}.pdb"
    if fp.exists() and fp.stat().st_size > 0:
        return fp
    if not hasattr(_download_sessions, "session"):
        _download_sessions.session = requests.Session()
    session = _download_sessions.session
    attempts = []

    def save_download(content, url):
        tmp = fp.with_suffix(".pdb.tmp")
        tmp.write_bytes(content)
        tmp.replace(fp)
        version = re.search(r"model_v(\d+)", url)
        fp.with_suffix(".provenance.json").write_text(json.dumps({
            "url": url, "version": version.group(1) if version else "unknown",
            "sha256": hashlib.sha256(content).hexdigest(),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2) + "\n")
        return fp
    urls = [
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v6.pdb",
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v4.pdb",
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v5.pdb",
    ]
    for url in urls:
        try:
            r = session.get(url, timeout=30)
            attempts.append(f"{url}: HTTP {r.status_code}")
            if r.status_code == 429:
                raise AlphaFoldRateLimitError(url, r.headers.get("Retry-After"))
        except requests.RequestException as error:
            attempts.append(f"{url}: {type(error).__name__}: {error}")
            continue
        if r.status_code == 200 and len(r.content) > 0:
            return save_download(r.content, url)

    try:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{pid}"
        r_api = session.get(api_url, timeout=30)
        attempts.append(f"{api_url}: HTTP {r_api.status_code}")
        if r_api.status_code == 429:
            raise AlphaFoldRateLimitError(api_url, r_api.headers.get("Retry-After"))
        if r_api.status_code == 200:
            data = r_api.json()
            if isinstance(data, list) and len(data) > 0 and "pdbUrl" in data[0]:
                pdb_url = data[0]["pdbUrl"]
                r_pdb = session.get(pdb_url, timeout=30)
                attempts.append(f"{pdb_url}: HTTP {r_pdb.status_code}")
                if r_pdb.status_code == 429:
                    raise AlphaFoldRateLimitError(pdb_url, r_pdb.headers.get("Retry-After"))
                if r_pdb.status_code == 200 and len(r_pdb.content) > 0:
                    return save_download(r_pdb.content, pdb_url)
    except (requests.RequestException, ValueError, KeyError) as error:
        attempts.append(f"API fallback: {type(error).__name__}: {error}")

    raise RuntimeError(f"PDB fetch failed for {pid}: {'; '.join(attempts)}")


# ---------------------- Graph construction ---------------------- #
def pdb_to_graph(fp: Path, cutoff: float = 8.0) -> Data:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("p", fp)
    residues = [r for r in struct.get_residues() if is_aa(r)]
    feats, coords = [], []
    for r in residues:
        if "CA" not in r:
            continue
        res_name = r.resname.strip().upper()
        aa = protein_letters_3to1.get(res_name, "X")
        vec = np.zeros(20, dtype=np.float32)
        if aa in AA_TO_IDX:
            vec[AA_TO_IDX[aa]] = 1.0
        feats.append(vec)
        coords.append(r["CA"].coord)
    coords = np.stack(coords)
    dmat = cdist(coords, coords)
    edge_index = np.array(np.nonzero((dmat < cutoff) & (dmat > 0)))
    return Data(
        x=torch.tensor(np.stack(feats), dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
    )

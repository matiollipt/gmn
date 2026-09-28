# ==============================================================================
# pdb_utils.py
# ==============================================================================

"""Utilities for downloading AlphaFold structures and converting them to graphs."""

from __future__ import annotations

from pathlib import Path

import requests
import numpy as np
import torch
from Bio.PDB import PDBParser, is_aa
from Bio.Data.PDBData import protein_letters_3to1
from scipy.spatial.distance import cdist
from torch_geometric.data import Data 

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA)}


# ---------------------- I/O helpers ---------------------- #
def download_alphafold(pid: str, outdir: Path) -> Path:
    """Download AlphaFold-predicted structure for *pid* (if absent)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fp = outdir / f"{pid}.pdb"
    if fp.exists() and fp.stat().st_size > 0:
        return fp
    urls = [
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v6.pdb",
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v4.pdb",
        f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v5.pdb",
    ]
    for url in urls:
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and len(r.content) > 0:
            fp.write_bytes(r.content)
            return fp

    try:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{pid}"
        r_api = requests.get(api_url, timeout=30)
        if r_api.status_code == 200:
            data = r_api.json()
            if isinstance(data, list) and len(data) > 0 and "pdbUrl" in data[0]:
                pdb_url = data[0]["pdbUrl"]
                r_pdb = requests.get(pdb_url, timeout=30)
                if r_pdb.status_code == 200 and len(r_pdb.content) > 0:
                    fp.write_bytes(r_pdb.content)
                    return fp
    except Exception:
        pass

    raise RuntimeError(f"PDB fetch failed for {pid}")


# ---------------------- Graph construction ---------------------- #
def pdb_to_graph(fp: Path, cutoff: float = 8.0) -> Data:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("p", fp)
    residues = [r for r in struct.get_residues() if is_aa(r)]
    feats, coords = [], []
    for r in residues:
        if "CA" not in r:
            continue
        res_name = r.resname.capitalize()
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

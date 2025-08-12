# %%
import textwrap, inspect

# Consolidated, cleaned project scripts after refactor
scripts = {}

# ================== fetch.py ==================
scripts["fetch.py"] = textwrap.dedent("""
    # Gold-standard PPI downloader & pre-processor.

    import re
    import ftplib
    import requests
    from pathlib import Path
    import pandas as pd
    from Bio import SeqIO
    from collections import defaultdict

    from .paths import EXTERNAL_DATA_DIR
    from .logger_setup import get_logger

    log = get_logger()


    class PPIDataDownloader:
        \"\"\"Download and tidy the Bernett et al. 2024 gold-standard PPI splits.\"\"\"

        BASE_URL = "https://api.figshare.com/v2"

        def __init__(self, outdir: Path = EXTERNAL_DATA_DIR):
            self.outdir = Path(outdir)
            self.outdir.mkdir(parents=True, exist_ok=True)
            self.data = defaultdict(dict)

        # --------------------------------------------------
        # 1. Figshare download
        # --------------------------------------------------
        def download_gsppi_dataset(
            self, article_id: int = 21591618, version: int = 3
        ) -> None:
            meta = requests.get(
                f"{self.BASE_URL}/articles/{article_id}/versions/{version}"
            ).json()
            for f in meta["files"]:
                fp = self.outdir / f["name"]
                if fp.exists():
                    log.info(f"{fp.name} already present – skip")
                    continue
                log.info(f"→ Download {fp.name}")
                r = requests.get(f["download_url"], stream=True)
                r.raise_for_status()
                with open(fp, "wb") as w:
                    for chunk in r.iter_content(8192):
                        w.write(chunk)

        # --------------------------------------------------
        # 2. Split loader / cleaner
        # --------------------------------------------------
        def load_split(
            self,
            split_prefix: str,
            remove_obsolete: bool = True,
            remove_dupes: bool = True,
            remove_self_loops: bool = True,
            add_sequences: bool = True,
            outdir: Path | None = None,
            tag: str | None = None,
        ) -> pd.DataFrame:
            \"\"\"Return a cleaned dataframe for *split_prefix* (train/val/test).\"\"\"
            outdir = Path(outdir) if outdir else self.outdir

            pos = pd.read_csv(
                self.outdir / f"{split_prefix}_pos_rr.txt",
                sep=r"\\s+",
                header=None,
                names=["InteractorA", "InteractorB"],
            )
            pos["Label"] = 1
            neg = pd.read_csv(
                self.outdir / f"{split_prefix}_neg_rr.txt",
                sep=r"\\s+",
                header=None,
                names=["InteractorA", "InteractorB"],
            )
            neg["Label"] = 0
            df = pd.concat([pos, neg], ignore_index=True)

            if remove_self_loops:
                df = df[df.InteractorA != df.InteractorB]

            if remove_obsolete:
                df = self._drop_obsolete(df)

            if remove_dupes:
                df = self._drop_duplicates(df)

            if add_sequences:
                df = self._add_swissprot_sequences(df)

            out_name = f"{tag or split_prefix}.csv"
            df.reset_index(drop=True).to_csv(outdir / out_name, index=False)
            return df

        # ------------------ helpers ------------------
        def _drop_obsolete(self, df: pd.DataFrame) -> pd.DataFrame:
            obsolete_file = self.outdir / "delac_sp.txt"
            if not obsolete_file.exists():
                log.info("Fetching obsolete accession list (SwissProt)")
                with ftplib.FTP("ftp.uniprot.org") as ftp:
                    ftp.login()
                    ftp.cwd(
                        "/pub/databases/uniprot/current_release/knowledgebase/complete/docs/"
                    )
                    with open(obsolete_file, "wb") as w:
                        ftp.retrbinary("RETR delac_sp.txt", w.write)

            obsolete = {
                line.strip()
                for line in open(obsolete_file)
                if re.match(r"^[A-Z]\\d", line)
            }
            keep = ~df.InteractorA.isin(obsolete) & ~df.InteractorB.isin(obsolete)
            return df[keep]

        def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
            key = df.apply(
                lambda r: "_".join(sorted([r.InteractorA, r.InteractorB])), axis=1
            )
            return df[~key.duplicated()].copy()

        def _add_swissprot_sequences(
            self,
            df: pd.DataFrame,
            fasta_file: Path = EXTERNAL_DATA_DIR / "human_swissprot_oneliner.fasta",
        ) -> pd.DataFrame:
            if not fasta_file.exists():
                raise FileNotFoundError(
                    "SwissProt FASTA missing – download separately or adjust path."
                )
            seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta_file, "fasta")}
            df["SequenceA"] = df.InteractorA.map(seqs)
            df["SequenceB"] = df.InteractorB.map(seqs)
            df.dropna(subset=["SequenceA", "SequenceB"], inplace=True)
            return df
""")

# ================== logger_setup.py ==================
scripts["logger_setup.py"] = textwrap.dedent("""
    \"\"\"Shared logger (file + stdout).\"\"\"

    import sys
    import logging
    from pathlib import Path

    from .paths import LOG_DIR

    LOG_FILE = LOG_DIR / "g_ppin.log"
    LOG_FILE.touch(exist_ok=True)

    _FMT = "%(asctime)s | %(levelname)-8s | %(message)s"
    _DATE = "%Y-%m-%d %H:%M:%S"

    logger = logging.getLogger("g-ppin")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        ch = logging.StreamHandler(sys.stdout)
        for h in (fh, ch):
            h.setFormatter(logging.Formatter(_FMT, datefmt=_DATE))
            logger.addHandler(h)


    def get_logger():
        \"\"\"Return the project-wide logger instance.\"\"\"
        return logger
""")

# ================== paths.py ==================
scripts["paths.py"] = textwrap.dedent("""
    \"\"\"Lightweight project-wide path registry (consolidated).\"\"\"

    from pathlib import Path

    # ────────────────────────────────────────────────
    # Directories
    # ────────────────────────────────────────────────
    PROJ_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJ_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    EXTERNAL_DATA_DIR = DATA_DIR / "external"
    INTERIM_DATA_DIR = DATA_DIR / "interim"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    EMB_PER_PROTEIN_DIR = INTERIM_DATA_DIR / "per_protein"
    EMB_PER_RESIDUE_DIR = INTERIM_DATA_DIR / "per_residue"
    GRAPHLET_DIR = EXTERNAL_DATA_DIR / "graphlets"
    ALPHAFOLD_DIR = EXTERNAL_DATA_DIR / "alphafold"
    MODELS_DIR = PROJ_ROOT / "models"
    LOG_DIR = PROJ_ROOT / "logs"

    # ────────────────────────────────────────────────
    # Canonical CSV splits
    # ────────────────────────────────────────────────
    TRAIN_FILE = INTERIM_DATA_DIR / "train.csv"
    VAL_FILE = INTERIM_DATA_DIR / "val.csv"
    TEST_FILE = INTERIM_DATA_DIR / "test.csv"

    # Ensure folders exist
    for _d in (
        RAW_DATA_DIR,
        EXTERNAL_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        GRAPHLET_DIR,
        ALPHAFOLD_DIR,
        LOG_DIR,
    ):
        _d.mkdir(parents=True, exist_ok=True)
""")

# ================== datasets.py ==================
scripts["datasets.py"] = textwrap.dedent("""
    \"\"\"Graph-centric Dataset utilities (merged).\"\"\"

    from __future__ import annotations

    from pathlib import Path
    from typing import Tuple

    import torch
    from torch.utils.data import Dataset
    from torch_geometric.data import Batch, Data

    from .paths import GRAPHLET_DIR

    # ---------------------- Generic PPI triple ---------------------- #
    class GraphDataset(Dataset):
        \"\"\"Return (*protein_id_A*, *protein_id_B*, *label*) triples.

        A lightweight wrapper that can be composed with a custom
        ``collate_fn`` to load embeddings or graphlets on-the-fly.
        \"\"\"

        def __init__(
            self,
            dataframe,
            col_a: str = "InteractorA",
            col_b: str = "InteractorB",
            col_y: str = "Label",
        ):
            self.df = dataframe.reset_index(drop=True)
            self.a, self.b, self.y = col_a, col_b, col_y

        def __len__(self):  # type: ignore[override]
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            return row[self.a], row[self.b], row[self.y]

    # ---------------------- Graphlet utilities ---------------------- #
    class GraphletLoader:
        \"\"\"Load per-protein graphlet graphs from ``GRAPHLET_DIR``.\"\"\"

        def __init__(self, graph_dir: Path = GRAPHLET_DIR):
            self.graph_dir = Path(graph_dir)

        def __call__(self, pid: str) -> Data:
            fp = self.graph_dir / f"{pid}.pt"
            if not fp.exists():
                raise FileNotFoundError(f"Graphlet file missing: {fp}")
            return torch.load(fp)

    class GraphletPairDataset(Dataset):
        \"\"\"Return pairs of graphlet graphs for link prediction.\"\"\"

        def __init__(self, dataframe, graph_dir: Path = GRAPHLET_DIR):
            self.df = dataframe.reset_index(drop=True)
            self.loader = GraphletLoader(graph_dir)

        def __len__(self) -> int:  # type: ignore[override]
            return len(self.df)

        def __getitem__(self, idx: int) -> Tuple[Data, Data, float]:
            row = self.df.iloc[idx]
            g_a = self.loader(row.InteractorA)
            g_b = self.loader(row.InteractorB)
            return g_a, g_b, float(row.Label)

    def collate_graphlet_pairs(batch):
        g1, g2, y = zip(*batch)
        return (
            Batch.from_data_list(g1),
            Batch.from_data_list(g2),
            torch.tensor(y, dtype=torch.float32),
        )
""")

# ================== models.py ==================
scripts["models.py"] = textwrap.dedent("""
    \"\"\"Core GNN link-prediction stack (GCNConv backbone).\"\"\"

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from torch_geometric.nn import GCNConv

    # ────────────────────────────────────────────────
    # Encoders
    # ────────────────────────────────────────────────
    class GCNEncoder(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, dropout: float = 0.5):
            super().__init__()
            self.conv1 = GCNConv(in_dim, 2 * hid_dim)
            self.bn1 = nn.BatchNorm1d(2 * hid_dim)
            self.conv2 = GCNConv(2 * hid_dim, hid_dim)
            self.bn2 = nn.BatchNorm1d(hid_dim)
            self.drop = dropout

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = self.bn1(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.drop, training=self.training)
            x = self.conv2(x, edge_index)
            x = self.bn2(x)
            return x


    class LinkPredictor(nn.Module):
        def __init__(self, in_dim: int, emb_dim: int, dropout: float = 0.5):
            super().__init__()
            self.encoder = GCNEncoder(in_dim, emb_dim, dropout)

        def forward(self, data):
            # ``data`` expected to have .x and .edge_index
            return self.encoder(data.x, data.edge_index)

        @staticmethod
        def decode(z, edge_idx):
            # Dot-product decoder
            src, dst = edge_idx
            return (z[src] * z[dst]).sum(dim=1)

    # ────────────────────────────────────────────────
    # Training helpers
    # ────────────────────────────────────────────────
    def _link_loss(pos_scores, neg_scores):
        pos = -torch.log(torch.sigmoid(pos_scores) + 1e-15).mean()
        neg = -torch.log(1 - torch.sigmoid(neg_scores) + 1e-15).mean()
        return pos + neg

    def train_epoch(model, data, optimizer):
        model.train()
        optimizer.zero_grad()
        z = model(data)
        pos_s = LinkPredictor.decode(z, data.pos_edge_label_index)
        neg_s = LinkPredictor.decode(z, data.neg_edge_label_index)
        loss = _link_loss(pos_s, neg_s)
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(model, data):
        model.eval()
        z = model(data)
        pos_s = LinkPredictor.decode(z, data.pos_edge_label_index)
        neg_s = LinkPredictor.decode(z, data.neg_edge_label_index)
        y_true = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)])
        y_prob = torch.sigmoid(torch.cat([pos_s, neg_s]))
        y_pred = (y_prob >= 0.5).float()
        acc = balanced_accuracy_score(y_true.cpu(), y_pred.cpu())
        auc = roc_auc_score(y_true.cpu(), y_prob.cpu())
        return acc, auc, _link_loss(pos_s, neg_s).item()
""")

# ================== graphlet_model.py ==================
scripts["graphlet_model.py"] = textwrap.dedent("""
    \"\"\"Graph neural network for graphlet-based protein representation.\"\"\"

    from __future__ import annotations

    from typing import Tuple

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from torch_geometric.nn import GCNConv, global_mean_pool


    class GraphletEncoder(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.2):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.dropout = dropout

        def forward(self, data):
            x = F.relu(self.conv1(data.x, data.edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, data.edge_index))
            return global_mean_pool(x, data.batch)


    class GraphletLinkPredictor(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int):
            super().__init__()
            self.encoder = GraphletEncoder(in_dim, hidden_dim)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, g1, g2):
            h1 = self.encoder(g1)
            h2 = self.encoder(g2)
            pair = torch.cat([h1 * h2, torch.abs(h1 - h2)], dim=1)
            return self.classifier(pair).squeeze(-1)

    # --------------------------------------------------
    # Training helpers
    # --------------------------------------------------
    def train_epoch(model, loader, optimizer, device) -> float:
        model.train()
        total_loss = 0.0
        for g1, g2, y in loader:
            g1, g2, y = g1.to(device), g2.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(g1, g2)
            loss = F.binary_cross_entropy_with_logits(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
        return total_loss / len(loader.dataset)


    @torch.no_grad()
    def evaluate(model, loader, device) -> Tuple[float, float, float]:
        model.eval()
        probs, targets = [], []
        total_loss = 0.0
        for g1, g2, y in loader:
            g1, g2 = g1.to(device), g2.to(device)
            out = torch.sigmoid(model(g1, g2))
            loss = F.binary_cross_entropy(out, y.to(device))
            total_loss += loss.item() * y.size(0)
            probs.append(out.cpu())
            targets.append(y)
        prob = torch.cat(probs)
        y_true = torch.cat(targets)
        pred = (prob >= 0.5).float()
        acc = balanced_accuracy_score(y_true, pred)
        auc = roc_auc_score(y_true, prob)
        return acc, auc, total_loss / len(loader.dataset)
""")

# ================== pdb_utils.py ==================
scripts["pdb_utils.py"] = textwrap.dedent("""
    \"\"\"Utilities for downloading AlphaFold structures and converting them to graphs.\"\"\"

    from __future__ import annotations

    from pathlib import Path

    import requests
    import numpy as np
    import torch
    from Bio.PDB import PDBParser, is_aa
    from Bio.PDB.Polypeptide import three_to_one
    from scipy.spatial.distance import cdist
    from torch_geometric.data import Data

    AA = "ACDEFGHIKLMNPQRSTVWY"
    AA_TO_IDX = {aa: i for i, aa in enumerate(AA)}

    # ---------------------- I/O helpers ---------------------- #
    def download_alphafold(pid: str, outdir: Path) -> Path:
        \"\"\"Download AlphaFold-predicted structure for *pid* (if absent).\"\"\"
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        fp = outdir / f"{pid}.pdb"
        if fp.exists():
            return fp
        url = f"https://alphafold.ebi.ac.uk/files/AF-{pid}-F1-model_v4.pdb"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"PDB fetch failed for {pid}")
        fp.write_bytes(r.content)
        return fp

    # ---------------------- Graph construction ---------------------- #
    def pdb_to_graph(fp: Path, cutoff: float = 8.0) -> Data:
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("p", fp)
        residues = [r for r in struct.get_residues() if is_aa(r)]
        feats, coords = [], []
        for r in residues:
            if "CA" not in r:
                continue
            aa = three_to_one(r.resname)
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
""")

# ================== protein_embedding.py ==================
scripts["protein_embedding.py"] = textwrap.dedent("""
    \"\"\"ProtBERT per-protein (and optional per-residue) embeddings.\"\"\"

    import re
    from pathlib import Path

    import pandas as pd
    import torch
    from tqdm.auto import tqdm
    from transformers import BertModel, BertTokenizer

    from .logger_setup import get_logger
    from .paths import EMB_PER_PROTEIN_DIR, EMB_PER_RESIDUE_DIR

    log = get_logger()


    class ProteinEmbedding:
        def __init__(
            self,
            per_protein_dir: Path = EMB_PER_PROTEIN_DIR,
            per_residue_dir: Path = EMB_PER_RESIDUE_DIR,
        ):
            self.per_protein_dir = Path(per_protein_dir)
            self.per_residue_dir = Path(per_residue_dir)
            self.per_protein_dir.mkdir(parents=True, exist_ok=True)
            self.per_residue_dir.mkdir(parents=True, exist_ok=True)

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = BertTokenizer.from_pretrained(
                "Rostlab/prot_bert", do_lower_case=False
            )
            self.model = BertModel.from_pretrained("Rostlab/prot_bert").to(
                self.device
            ).eval()
            if self.device != "cpu":  # half-precision on GPU
                self.model = self.model.half()

        # --------------------------------------------------
        # Main API
        # --------------------------------------------------
        def embed_dataframe(
            self,
            df: pd.DataFrame,
            batch_size: int = 8,
            min_len: int = 50,
            max_len: int = 10_000,
            per_residue: bool = False,
        ):
            \"\"\"Embed all unique sequences in *df* and save to disk.\"\"\"
            interactor_seq = self._collect_sequences(df)
            valid = {
                pid: seq
                for pid, seq in interactor_seq.items()
                if min_len <= len(seq) < max_len
            }
            excluded = set(interactor_seq) - set(valid)
            if excluded:
                log.info(f"Excluded {len(excluded)} proteins (length filter)")

            # Sort long→short for efficiency
            seq_items = sorted(valid.items(), key=lambda x: len(x[1]), reverse=True)

            for i in tqdm(range(0, len(seq_items), batch_size), desc="Embedding"):
                ids, seqs = zip(*seq_items[i : i + batch_size])
                toks = self._tokenize(seqs).to(self.device)
                with torch.no_grad():
                    h = self.model(**toks).last_hidden_state  # (B, L, H)
                for j, pid in enumerate(ids):
                    L = len(seqs[j])
                    resid = h[j, :L].cpu()
                    # per-protein (mean-pooled)
                    torch.save(resid.mean(0), self.per_protein_dir / f"{pid}.pt")
                    if per_residue:
                        torch.save(resid, self.per_residue_dir / f"{pid}.pt")

        # ------------------ helpers ------------------
        def _collect_sequences(self, df: pd.DataFrame):
            seqs = {}
            for a, b, sa, sb in zip(
                df.InteractorA, df.InteractorB, df.SequenceA, df.SequenceB
            ):
                if a not in seqs:
                    seqs[a] = sa
                if b not in seqs:
                    seqs[b] = sb
            return {pid: re.sub(r"[UZOB]", "X", seq) for pid, seq in seqs.items()}

        def _tokenize(self, seqs):
            spaced = [" ".join(s) for s in seqs]
            return self.tokenizer(
                spaced,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=True,
            )
""")

# ------------------------------------------------------------------
# Pretty-print the scripts so the user can copy them easily
# ------------------------------------------------------------------
for fname, code in scripts.items():
    print(f"# {'='*78}\n# {fname}\n# {'='*78}")
    print(code)
    print("\n\n")
# %%

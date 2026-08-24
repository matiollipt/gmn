# ==============================================================================
# datasets.py
# ==============================================================================

"""Graph-centric Dataset utilities (merged)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from .paths import GRAPHLET_DIR


# ---------------------- Generic PPI triple ---------------------- #
class GraphDataset(Dataset):
    """Return (*protein_id_A*, *protein_id_B*, *label*) triples.

    A lightweight wrapper that can be composed with a custom
    ``collate_fn`` to load embeddings or graphlets on-the-fly.
    """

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
    """Load per-protein graphlet graphs from ``GRAPHLET_DIR``."""

    def __init__(self, graph_dir: Path = GRAPHLET_DIR):
        self.graph_dir = Path(graph_dir)

    def __call__(self, pid: str) -> Data:
        fp = self.graph_dir / f"{pid}.pt"
        if not fp.exists():
            raise FileNotFoundError(f"Graphlet file missing: {fp}")
        return torch.load(fp, weights_only=False)


class GraphletPairDataset(Dataset):
    """Return pairs of graphlet graphs for link prediction."""

    def __init__(
        self,
        dataframe,
        graph_dir: Path = GRAPHLET_DIR,
        filter_missing: bool = True,
    ):
        self.loader = GraphletLoader(graph_dir)
        df = dataframe.reset_index(drop=True)
        if filter_missing:
            graph_dir = Path(graph_dir)
            existing = {p.stem for p in graph_dir.glob("*.pt")}
            if not existing:
                raise RuntimeError(
                    f"No graphlet (.pt) files found in '{graph_dir}'. "
                    "Run 'uv run scripts/build_alphafold_db.py' first to generate structural graphlets."
                )
            keep = df.InteractorA.isin(existing) & df.InteractorB.isin(existing)
            df = df[keep].reset_index(drop=True)
            if len(df) == 0:
                raise RuntimeError(
                    f"No interactor pairs in dataframe have matching graphlets in '{graph_dir}'."
                )
        self.df = df

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[Data, Data, float]:
        row = self.df.iloc[idx]
        g_a = self.loader(row.InteractorA)
        g_b = self.loader(row.InteractorB)
        return g_a, g_b, float(row.Label)


def collate_graphlet_pairs(batch: list[tuple[Data, Data, float]]):
    g1, g2, y = zip(*batch)
    return (
        Batch.from_data_list(list(g1)),
        Batch.from_data_list(list(g2)),
        torch.tensor(y, dtype=torch.float32),
    )

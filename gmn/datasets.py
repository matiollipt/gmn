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

from .paths import ALPHAFOLD_DIR, GRAPHLET_DIR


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
        graph = torch.load(fp, weights_only=False)
        validate_graphlet(graph)
        return graph


def validate_graphlet(graph: Data) -> None:
    """Reject stale graphs with missing amino-acid signal before optimization."""
    if not isinstance(graph, Data) or graph.x is None or graph.x.ndim != 2 or graph.x.shape[1] < 1 or not graph.num_nodes:
        raise ValueError("graphlet needs a nonempty [residues, features] matrix")
    if not torch.isfinite(graph.x).all():
        raise ValueError("graphlet features must be finite")
    if graph.x.shape[1] == 20 and (
        not torch.all((graph.x == 0) | (graph.x == 1)) or
        not torch.all(graph.x.sum(dim=1) == 1)
    ):
        raise ValueError("graphlet amino-acid features are empty or not one-hot; rebuild from PDB")
    if not torch.count_nonzero(graph.x):
        raise ValueError("graphlet features are all zero; rebuild from PDB")
    if graph.edge_index is None or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2 or graph.edge_index.dtype != torch.long:
        raise ValueError("graphlet edge_index must have shape [2, edges]")
    if graph.edge_index.numel() and (graph.edge_index.min() < 0 or graph.edge_index.max() >= graph.num_nodes):
        raise ValueError("graphlet edge indices are out of range")


def prepare_graphlets(protein_ids, output_dir: Path, *, source_dir: Path = GRAPHLET_DIR,
                      pdb_dir: Path = ALPHAFOLD_DIR) -> dict:
    """Copy valid graphlets or rebuild stale ones in an isolated experiment cache."""
    from gmn.pdb_utils import pdb_to_graph
    from gmn.progress import progress

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"reused": 0, "copied": 0, "rebuilt": 0, "excluded": {}}
    counts = {key: 0 for key in ("reused", "copied", "rebuilt")}
    for pid in progress(sorted(set(protein_ids)), desc="Validate/rebuild graphlets",
                        unit="protein", metrics=counts, item_label=str):
        destination = output_dir / f"{pid}.pt"
        graph = None
        if destination.exists():
            try:
                graph = torch.load(destination, weights_only=False)
                validate_graphlet(graph)
                report["reused"] += 1
                counts["reused"] += 1
                continue
            except (ValueError, OSError, RuntimeError, EOFError):
                graph = None
        source = Path(source_dir) / f"{pid}.pt"
        if source.exists():
            try:
                graph = torch.load(source, weights_only=False)
                validate_graphlet(graph)
            except (ValueError, OSError, RuntimeError, EOFError):
                graph = None
        if graph is None:
            try:
                graph = pdb_to_graph(Path(pdb_dir) / f"{pid}.pdb")
                validate_graphlet(graph)
                report["rebuilt"] += 1
                counts["rebuilt"] += 1
            except (ValueError, OSError, FileNotFoundError) as error:
                report["excluded"][pid] = str(error)
                continue
        else:
            report["copied"] += 1
            counts["copied"] += 1
        torch.save(graph, destination)
    return report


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

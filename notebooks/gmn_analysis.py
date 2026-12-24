"""Local, read-only analysis helpers shared by the EDA and explainability notebooks.

No downloads, training, MLflow writes, or reuse of legacy graphlet tensors.
"""

from __future__ import annotations

import hashlib
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

from gmn.progress import progress
from gmn.paths import (
    ALPHAFOLD_DIR, EMB_PER_PROTEIN_DIR, TEST_FILE, TRAIN_FILE, VAL_FILE,
)
from gmn.variational_ppi import AA, build_protein_graph, protein_graph_from_pdb

SPLIT_PATHS = {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}
COLORS = {"train": "#286090", "val": "#b07816", "test": "#9c4875"}
MODEL_COLORS = {"gcn": "#286090", "sage": "#b07816", "gat": "#9c4875", "gin": "#617733"}


def configure_plots():
    plt.rcParams.update({
        "figure.dpi": 110, "figure.figsize": (10, 4), "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 12, "axes.grid": False, "savefig.bbox": "tight",
    })


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_keys(df):
    """Order-invariant identities, using tuples rather than ambiguous strings."""
    return pd.Series(
        list(zip(np.minimum(df.InteractorA, df.InteractorB),
                 np.maximum(df.InteractorA, df.InteractorB))), index=df.index,
    )


def load_splits(paths=None):
    result = {}
    required = ["InteractorA", "InteractorB", "Label", "SequenceA", "SequenceB"]
    for name, path in progress((SPLIT_PATHS if paths is None else paths).items(), desc="Load PPI splits", unit="split", item_label=lambda item: item[0]):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run the dataset preprocessing pipeline first.")
        df = pd.read_csv(path)
        if not set(required).issubset(df.columns):
            raise ValueError(f"{path.name}: required columns are {required}")
        if df[required].isna().any().any() or not df.Label.isin([0, 1]).all():
            raise ValueError(f"{path.name}: null inputs or non-binary labels")
        if df.empty:
            raise ValueError(f"{path.name}: empty split")
        result[name] = df
    return result


def protein_registry(splits):
    rows = []
    for name, df in progress(splits.items(), desc="Build protein registry", unit="split", item_label=lambda item: item[0]):
        endpoints = pd.concat([
            df[[f"Interactor{s}", f"Sequence{s}"]].set_axis(["uniprot_id", "sequence"], axis=1)
            for s in "AB"
        ], ignore_index=True)
        conflicts = endpoints.groupby("uniprot_id").sequence.nunique()
        if (conflicts > 1).any():
            raise ValueError(f"Conflicting sequences in {name}: {conflicts[conflicts > 1].index[:5].tolist()}")
        registry = endpoints.drop_duplicates("uniprot_id").copy()
        registry["split"] = name
        registry["length"] = registry.sequence.str.len()
        registry["endpoint_count"] = registry.uniprot_id.map(endpoints.uniprot_id.value_counts())
        registry["standard_sequence"] = registry.sequence.map(lambda s: bool(s) and set(s) <= set(AA))
        rows.append(registry)
    return pd.concat(rows, ignore_index=True)


def split_summary(splits):
    rows = []
    for name, df in progress(splits.items(), desc="Summarize PPI splits", unit="split", item_label=lambda item: item[0]):
        keys = pair_keys(df)
        grouped_labels = df.Label.groupby(keys).nunique()
        positive, negative = int(df.Label.eq(1).sum()), int(df.Label.eq(0).sum())
        rows.append(dict(
            split=name, pairs=len(df), proteins=len(set(df.InteractorA) | set(df.InteractorB)),
            positive=positive, negative=negative, positive_fraction=positive / len(df),
            positive_negative_ratio=positive / negative if negative else np.nan,
            unique_pairs=keys.nunique(), duplicate_rows=int(keys.duplicated().sum()),
            conflicting_pair_labels=int(grouped_labels.gt(1).sum()),
            self_pairs=int(df.InteractorA.eq(df.InteractorB).sum()),
        ))
    return pd.DataFrame(rows).set_index("split")


def overlap_summary(splits):
    rows = []
    for left, right in progress(list(combinations(splits, 2)), desc="Audit split overlap", unit="comparison", item_label=lambda item: " / ".join(item)):
        a, b = splits[left], splits[right]
        proteins_a, proteins_b = set(a.InteractorA) | set(a.InteractorB), set(b.InteractorA) | set(b.InteractorB)
        sequences_a, sequences_b = set(a.SequenceA) | set(a.SequenceB), set(b.SequenceA) | set(b.SequenceB)
        rows.append({"comparison": f"{left} / {right}",
                     "shared_proteins": len(proteins_a & proteins_b),
                     "shared_pairs": len(set(pair_keys(a)) & set(pair_keys(b))),
                     "shared_exact_sequences": len(sequences_a & sequences_b)})
    return pd.DataFrame(rows).set_index("comparison")


def positive_network(df):
    """Only Label=1 contributes edges; all endpoint proteins remain as nodes."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted(set(df.InteractorA) | set(df.InteractorB)))
    graph.add_edges_from(df.loc[df.Label.eq(1), ["InteractorA", "InteractorB"]].itertuples(index=False, name=None))
    return graph


def network_summary(graph):
    sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    return dict(proteins=graph.number_of_nodes(), positive_edges=graph.number_of_edges(),
                components=len(sizes), isolates=nx.number_of_isolates(graph),
                largest_component=sizes[0] if sizes else 0,
                mean_degree=np.mean([d for _, d in graph.degree()]) if graph else np.nan,
                density=nx.density(graph))


def plot_network_sample(graph, ax, title, max_nodes=70, seed=42):
    if not graph.number_of_edges():
        ax.text(.5, .5, "No positive interactions", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    component = max(nx.connected_components(graph), key=len)
    hub = min(component, key=lambda n: (-graph.degree(n), n))
    visited = [hub]
    for _, target in nx.bfs_edges(graph.subgraph(component), hub, sort_neighbors=sorted):
        visited.append(target)
        if len(visited) >= max_nodes:
            break
    sample = graph.subgraph(visited[:max_nodes])
    layout = nx.spring_layout(sample, seed=seed)
    degrees = dict(sample.degree())
    nx.draw_networkx_edges(sample, layout, ax=ax, edge_color="#999999", width=.6, alpha=.45)
    nx.draw_networkx_nodes(sample, layout, ax=ax, node_size=[18 + 4 * degrees[n] for n in sample],
                           node_color="#286090", edgecolors="white", linewidths=.4)
    labels = sorted(sample, key=lambda n: (-degrees[n], n))[:3]
    nx.draw_networkx_labels(sample, layout, labels={n: n for n in labels}, font_size=8, ax=ax)
    ax.set_title(f"{title}: {len(sample)} proteins\nBFS view of largest positive component")
    ax.set_axis_off()


def graph_stats(graph):
    edges, spatial = graph.edge_index, graph.spatial_edge_index
    n = graph.num_nodes
    union_count = int((edges[0] < edges[1]).sum())
    spatial_count = int((spatial[0] < spatial[1]).sum())
    return {"uniprot_id": graph.uniprot_id, "residues": n,
            "spatial_contacts": spatial_count, "union_edges": union_count,
            "sequence_only_edges": union_count - spatial_count,
            "mean_degree": 2 * union_count / n,
            "union_density": 2 * union_count / (n * (n - 1)) if n > 1 else 0.0}


def inspect_cached_graphs(registry, per_split=20, seed=42):
    """Bounded structure audit; sample only length-eligible locally cached proteins."""
    graphs, audit = {}, []
    cached = {p.stem for p in ALPHAFOLD_DIR.glob("*.pdb") if p.stat().st_size}
    for name, frame in registry.groupby("split", sort=False):
        candidates = frame[frame.uniprot_id.isin(cached) & frame.length.between(1, 1500) & frame.standard_sequence]
        sample = candidates.sort_values("uniprot_id").sample(n=min(per_split, len(candidates)), random_state=seed)
        for row in progress(sample.itertuples(index=False), total=len(sample),
                            desc=f"{name} | validate local structures", unit="protein",
                            item_label=lambda row: row.uniprot_id):
            try:
                graph = protein_graph_from_pdb(row.uniprot_id, row.sequence)
            except ValueError as error:
                audit.append({"split": name, "uniprot_id": row.uniprot_id, "status": str(error).split(": ", 1)[-1]})
                continue
            graphs[row.uniprot_id] = graph
            audit.append({"split": name, "uniprot_id": row.uniprot_id, "status": "valid"})
    return graphs, pd.DataFrame(audit, columns=["split", "uniprot_id", "status"])


def plot_residue_graph(graph, ax, max_nodes=160, saliency=None):
    """Native 3-D coordinates; optionally bound the view to a residue prefix."""
    n = min(graph.num_nodes, max_nodes)
    pos = graph.pos.detach().cpu().numpy()[:n]
    edges = graph.edge_index.detach().cpu().numpy()
    keep = (edges[0] < edges[1]) & (edges[1] < n)
    for i, j in edges[:, keep].T:
        ax.plot(*pos[[i, j]].T, color="#aaaaaa", alpha=.20, linewidth=.5)
    color = np.arange(n) + 1 if saliency is None else np.asarray(saliency)[:n]
    scatter = ax.scatter(*pos.T, c=color, cmap="viridis", s=12, depthshade=False)
    ax.set(xlabel="x (Å)", ylabel="y (Å)", zlabel="z (Å)")
    ax.set_title(f"{graph.uniprot_id}: {graph.num_nodes} residues\nview: 1–{n}")
    return scatter


def cached_test_cohort(test, pairs_per_class=6, max_candidates_per_class=150, seed=42):
    """A diagnostic cohort, not reconstruction of the historical benchmark sample."""
    pdb_ids = {p.stem for p in ALPHAFOLD_DIR.glob("*.pdb") if p.stat().st_size}
    emb_ids = {p.stem for p in EMB_PER_PROTEIN_DIR.glob("*.pt")}
    available = pdb_ids & emb_ids
    candidates = test[test.InteractorA.isin(available) & test.InteractorB.isin(available)]
    graphs, failed, selected, attempts = {}, {}, [], []
    for label in (0, 1):
        sample = candidates[candidates.Label.eq(label)].sort_values(["InteractorA", "InteractorB"]).sample(frac=1, random_state=seed)
        count = 0
        for row in progress(sample.head(max_candidates_per_class).itertuples(index=False),
                            total=min(len(sample), max_candidates_per_class),
                            desc=f"Select diagnostic pairs | label {label}", unit="candidate",
                            item_label=lambda row: f"{row.InteractorA} / {row.InteractorB}"):
            valid = True
            for pid, seq in ((row.InteractorA, row.SequenceA), (row.InteractorB, row.SequenceB)):
                if pid in failed:
                    valid = False
                    break
                if pid not in graphs:
                    try:
                        embedding = torch.load(EMB_PER_PROTEIN_DIR / f"{pid}.pt", map_location="cpu", weights_only=True)
                        if embedding.shape != (1024,) or not torch.isfinite(embedding).all():
                            raise ValueError("cached embedding must be finite [1024]")
                        graphs[pid] = protein_graph_from_pdb(pid, seq, protein_embedding=embedding.float())
                    except (ValueError, OSError, RuntimeError) as error:
                        failed[pid] = str(error)
                        valid = False
                        break
                if graphs[pid].sequence != seq:
                    raise ValueError(f"Conflicting sequences for {pid}")
            attempts.append({"Label": label, "valid": valid})
            if valid:
                selected.append(row._asdict())
                count += 1
                if count == pairs_per_class:
                    break
    cohort = pd.DataFrame(selected, columns=test.columns)
    if cohort.empty:
        raise RuntimeError("No local valid test pairs with cached [1024] embeddings; build the structure/embedding caches first.")
    used = set(cohort.InteractorA) | set(cohort.InteractorB)
    graphs = {pid: graphs[pid] for pid in sorted(used)}
    return cohort.reset_index(drop=True), graphs, failed, pd.DataFrame(attempts)


def pair_logit(model, a, b):
    """Deterministic posterior-mean inference without reconstruction overhead."""
    left = model.encode_proteins(a, sample=False)
    right = model.encode_proteins(b, sample=False)
    return model.decode_pairs(left, right)


def rebuild_graph(graph, **options):
    return build_protein_graph(
        graph.uniprot_id, graph.sequence, graph.pos, graph.residue_features,
        protein_embedding=graph.protein_embedding if "protein_embedding" in graph else None,
        positional_dim=graph.seq_pe.shape[1], **options,
    )


def perturb_graph(graph, mode):
    """Clone inputs; preserve alignment and distance attributes under perturbation."""
    if mode.startswith("radius_"):
        return rebuild_graph(graph, radius=float(mode.split("_")[1]))
    if mode.startswith("knn_"):
        return rebuild_graph(graph, spatial_mode="knn", k=int(mode.split("_")[1]))
    result = graph.clone()
    if mode == "zero_aa":
        result.residue_features[:, :20] = 0
        result.x[:, :20] = 0
    elif mode == "zero_pe":
        result.seq_pe.zero_()
        result.x[:, graph.residue_features.shape[1]:] = 0
    elif mode == "zero_embedding":
        if "protein_embedding" not in result:
            raise ValueError("zero_embedding requires a per-protein embedding")
        result.protein_embedding.zero_()
    elif mode in {"sequence_only", "spatial_only"}:
        i, j = graph.edge_index
        keep = (graph.seq_pos[i] - graph.seq_pos[j]).abs().eq(1)
        if mode == "spatial_only":
            n = graph.num_nodes
            spatial_keys = graph.spatial_edge_index[0] * n + graph.spatial_edge_index[1]
            keep = torch.isin(i * n + j, spatial_keys)
        result.edge_index, result.edge_attr = graph.edge_index[:, keep], graph.edge_attr[keep]
        if mode == "sequence_only":
            result.spatial_edge_index = torch.empty((2, 0), dtype=torch.long, device=graph.x.device)
    else:
        raise ValueError(f"Unknown perturbation {mode}")
    return result


def permute_graph(graph, seed=42):
    result = graph.clone()
    perm = torch.randperm(graph.num_nodes, generator=torch.Generator().manual_seed(seed))
    inverse = torch.argsort(perm)
    for key in ("x", "pos", "residue_features", "seq_pos", "seq_pe"):
        result[key] = graph[key][perm]
    result.edge_index = inverse[graph.edge_index]
    result.spatial_edge_index = inverse[graph.spatial_edge_index]
    return result


def input_saliency(model, a, b):
    """Absolute input × logit-gradient; local sensitivity, not causal attribution."""
    left, right = a.clone(), b.clone()
    tensors = []
    for graph in (left, right):
        graph.x = graph.x.detach().requires_grad_(True)
        tensors.append(graph.x)
        if "protein_embedding" in graph:
            graph.protein_embedding = graph.protein_embedding.detach().requires_grad_(True)
            tensors.append(graph.protein_embedding)
    logit = pair_logit(model, left, right).sum()
    grads = torch.autograd.grad(logit, tensors)
    values = {id(t): (t * grad).abs().detach().cpu() for t, grad in zip(tensors, grads)}
    residue_scores, group_scores = [], {"AA": 0., "position": 0., "ProtBERT": 0.}
    for graph in (left, right):
        scores = values[id(graph.x)]
        residue_scores.append(scores[:, :20].sum(-1).numpy())
        group_scores["AA"] += float(scores[:, :20].sum())
        group_scores["position"] += float(scores[:, 20:].sum())
        if "protein_embedding" in graph:
            group_scores["ProtBERT"] += float(values[id(graph.protein_embedding)].sum())
    return residue_scores, group_scores


def mask_residues(graph, indices):
    result = graph.clone()
    result.x[indices, :20] = 0
    result.residue_features[indices, :20] = 0
    return result

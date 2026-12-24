"""Spatial/sequence GNN baselines with a protein-level variational bottleneck.

Minimal training integration (graphs must be built with this module)::

    dataset = ProteinPairDataset(pairs, graphs_by_uniprot_id)
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_graphlet_pairs)
    model = VariationalPPIPredictor(backbone_type="gin")
    for a, b, labels in loader:
        optimizer.zero_grad()
        losses = joint_loss(model(a, b), labels)
        losses["total"].backward()
        optimizer.step()

Use gmn.datasets.collate_graphlet_pairs and torch.utils.data.DataLoader. This
module does not download models, write caches, or replace legacy graph artifacts.
External residue embeddings must already be aligned to the supplied sequence.
Posterior sigma and sampled probability spread describe *latent* uncertainty;
they are not calibrated epistemic uncertainty or a guarantee of OOD performance.
Reconstruction encourages retention of topology, not graph-isomorphism proofs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    GATv2Conv, GCNConv, GINEConv, SAGEConv, global_add_pool, global_mean_pool,
)

from gmn.datasets import GraphDataset

BackboneType = Literal["gcn", "sage", "gat", "gin"]
AA = "ACDEFGHIKLMNPQRSTVWY"
GRAPH_TENSORS = (
    "x", "pos", "residue_features", "seq_pos", "seq_pe", "edge_index",
    "edge_attr", "spatial_edge_index",
)


def sinusoidal_encoding(positions: Tensor, dim: int = 16) -> Tensor:
    """Encode persistent sequence positions, independent of node storage order."""
    if dim <= 0:
        raise ValueError("positional dimension must be positive")
    frequency = torch.exp(torch.arange(0, dim, 2, device=positions.device).float()
                          * (-math.log(10000.0) / dim))
    angle = positions.float()[:, None] * frequency
    result = angle.new_empty((len(positions), dim))
    result[:, 0::2] = angle.sin()
    result[:, 1::2] = angle[:, :dim // 2].cos()
    return result


def compose_residue_features(
    sequence: str, residue_embedding, *, include_onehot: bool = True
) -> Tensor:
    """Combine 20-dim amino acid one-hot features with per-residue sequence embeddings."""
    if not 1 <= len(sequence) <= 1500 or any(aa not in AA for aa in sequence):
        raise ValueError("sequence must contain 1–1500 standard amino acids")
    emb = torch.as_tensor(residue_embedding, dtype=torch.float32)
    n = len(sequence)
    if emb.ndim != 2 or emb.shape[0] != n or emb.shape[1] < 1 or not torch.isfinite(emb).all():
        raise ValueError("residue_embedding must be finite [sequence_length, embedding_dim]")
    if not include_onehot:
        return emb
    indices = torch.tensor([AA.index(aa) for aa in sequence], device=emb.device)
    onehot = F.one_hot(indices, num_classes=20).float()
    return torch.cat((onehot, emb), dim=1)


def build_protein_graph(
    uniprot_id: str, sequence: str, coords, residue_features=None, *,
    protein_embedding=None,
    positional_dim: int = 16, spatial_mode: Literal["radius", "knn"] = "radius",
    radius: float = 8.0, k: int = 16,
) -> Data:
    """Build a single aligned protein graph; edge_attr stores C-alpha distance in Å.

    Spatial edges are symmetric, with no self edges. Message-passing edges are
    their union with consecutive sequence neighbors. Radius uses strict '<'.
    k-NN ties are resolved by sequence order before symmetrization.
    """
    if not isinstance(uniprot_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", uniprot_id):
        raise ValueError("uniprot_id must be a nonempty accession string")
    if not 1 <= len(sequence) <= 1500 or any(aa not in AA for aa in sequence):
        raise ValueError("sequence must contain 1–1500 standard amino acids")
    if spatial_mode not in {"radius", "knn"}:
        raise ValueError("spatial_mode must be radius or knn")
    if not math.isfinite(radius) or radius <= 0 or type(k) is not int or k < 1:
        raise ValueError("radius must be positive and finite; k must be a positive integer")
    pos = torch.as_tensor(coords, dtype=torch.float32)
    n = len(sequence)
    if pos.shape != (n, 3) or not torch.isfinite(pos).all():
        raise ValueError("coords must be finite [sequence_length, 3] coordinates")
    if residue_features is None:
        indices = torch.tensor([AA.index(aa) for aa in sequence], device=pos.device)
        features = F.one_hot(indices, num_classes=20).float()
    else:
        features = torch.as_tensor(residue_features, dtype=torch.float32, device=pos.device)
    if (features.ndim != 2 or features.shape[0] != n or features.shape[1] < 1
            or not torch.isfinite(features).all()):
        raise ValueError("residue_features must be finite [sequence_length, feature_dim]")
    prot_emb = None
    if protein_embedding is not None:
        prot_emb = torch.as_tensor(protein_embedding, dtype=torch.float32, device=pos.device)
        if prot_emb.ndim == 1:
            prot_emb = prot_emb.unsqueeze(0)
        if (prot_emb.ndim != 2 or prot_emb.shape[0] != 1 or prot_emb.shape[1] < 1
                or not torch.isfinite(prot_emb).all()):
            raise ValueError("protein_embedding must be a finite [dim] or [1, dim] tensor")
    seq_pos = torch.arange(n, device=pos.device)
    pe = sinusoidal_encoding(seq_pos, positional_dim)
    distances = torch.cdist(pos, pos)
    if spatial_mode == "radius":
        spatial = distances < radius
        spatial.fill_diagonal_(False)
    else:
        ranked = distances.clone()
        ranked.fill_diagonal_(float("inf"))
        neighbors = ranked.argsort(dim=1, stable=True)[:, :min(k, n - 1)]
        spatial = torch.zeros((n, n), dtype=torch.bool, device=pos.device)
        spatial.scatter_(1, neighbors, True)
        spatial = spatial | spatial.T
    union = spatial.clone()
    consecutive = seq_pos[:-1]
    union[consecutive, consecutive + 1] = True
    union[consecutive + 1, consecutive] = True
    edges = union.nonzero().T.contiguous()
    data = Data(
        x=torch.cat((features, pe), dim=1), pos=pos, residue_features=features,
        seq_pos=seq_pos, seq_pe=pe, edge_index=edges,
        edge_attr=distances[edges[0], edges[1]].unsqueeze(-1),
        spatial_edge_index=spatial.nonzero().T.contiguous(),
        uniprot_id=uniprot_id, sequence=sequence,
    )
    if prot_emb is not None:
        data.protein_embedding = prot_emb
    return data


def protein_graph_from_pdb(
    uniprot_id: str, sequence: str, path: str | Path | None = None,
    residue_features=None, *, protein_embedding=None, **graph_options,
) -> Data:
    """Read a validated local PDB. No fetches or legacy graph-cache reuse."""
    from Bio.PDB import PDBParser
    from gmn.baseline import validate_structure
    from gmn.paths import ALPHAFOLD_DIR

    path = Path(path) if path is not None else ALPHAFOLD_DIR / f"{uniprot_id}.pdb"
    validation = validate_structure(path, sequence)
    if not validation["eligible"]:
        raise ValueError(f"{uniprot_id}: {validation['exclusion_reason']}")
    structure = PDBParser(QUIET=True, PERMISSIVE=False).get_structure(uniprot_id, path)
    residues = [r for r in structure.get_residues() if r.id[0] != "W"]
    graph = build_protein_graph(
        uniprot_id, sequence, [r["CA"].coord.tolist() for r in residues],
        residue_features, protein_embedding=protein_embedding, **graph_options,
    )
    graph.structure_sha256 = validation["structure_sha256"]
    return graph


class ProteinPairDataset(GraphDataset):
    """Prepared-graph adapter for the existing GMN pair collator; no filtering."""

    def __init__(self, dataframe, graphs: Mapping[str, Data]):
        super().__init__(dataframe)
        self.graphs = graphs
        if not self.df[self.y].isin([0, 1]).all():
            raise ValueError("Label must be binary")
        for pid in set(self.df[self.a]) | set(self.df[self.b]):
            if pid not in graphs:
                raise ValueError(f"missing prepared graph for {pid}")
            if graphs[pid].uniprot_id != pid:
                raise ValueError(f"graph identity does not match {pid}")

    def __getitem__(self, idx):
        a, b, y = super().__getitem__(idx)
        return self.graphs[a], self.graphs[b], float(y)


class GNNBackbone(nn.Module):
    """Shared two-layer encoder; SAGE uses topology without edge attributes."""

    def __init__(self, in_dim: int, hidden_dim: int = 64,
                 backbone_type: BackboneType = "gcn", dropout: float = 0.2):
        super().__init__()
        if backbone_type not in {"gcn", "sage", "gat", "gin"}:
            raise ValueError(f"unknown backbone_type: {backbone_type}")
        if min(in_dim, hidden_dim) < 1 or not 0 <= dropout < 1:
            raise ValueError("dimensions must be positive and dropout in [0,1)")
        self.backbone_type, self.dropout = backbone_type, dropout
        layers = []
        for input_dim in (in_dim, hidden_dim):
            if backbone_type == "gcn":
                layer = GCNConv(input_dim, hidden_dim)
            elif backbone_type == "sage":
                layer = SAGEConv(input_dim, hidden_dim)
            elif backbone_type == "gat":
                layer = GATv2Conv(input_dim, hidden_dim, heads=4, concat=False,
                                  edge_dim=1, fill_value=0.0, dropout=dropout)
            else:
                layer = GINEConv(nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                 nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)), edge_dim=1)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

    def forward(self, graph: Batch) -> tuple[Tensor, Tensor]:
        x = graph.x
        for layer in self.layers:
            if self.backbone_type == "gcn":
                x = layer(x, graph.edge_index, torch.exp(-graph.edge_attr[:, 0] / 8.0))
            elif self.backbone_type == "sage":
                x = layer(x, graph.edge_index)
            else:
                x = layer(x, graph.edge_index, graph.edge_attr / 8.0)
            x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        pooled = torch.cat((global_add_pool(x, graph.batch),
                            global_mean_pool(x, graph.batch)), dim=-1)
        return x, pooled


@dataclass
class ProteinFingerprint:
    """Batched fingerprints: IDs in row order; Gaussian tensors have shape [B,L]."""

    uniprot_id: tuple[str, ...]
    mu: Tensor
    logvar: Tensor
    sigma: Tensor
    z: Tensor

    def select(self, indices: Tensor) -> ProteinFingerprint:
        return ProteinFingerprint(tuple(self.uniprot_id[i] for i in indices.tolist()),
                                  *(getattr(self, name)[indices]
                                    for name in ("mu", "logvar", "sigma", "z")))


@dataclass
class Reconstruction:
    features: Tensor
    targets: Tensor
    node_batch: Tensor
    contact_logits: tuple[Tensor, ...]
    contact_targets: tuple[Tensor, ...]
    contact_pairs: tuple[Tensor, ...]  # Global node indices within the unique batch.


@dataclass
class PPIOutput:
    logits: Tensor
    fingerprints: ProteinFingerprint  # Unique proteins, once each for auxiliary losses.
    a: ProteinFingerprint
    b: ProteinFingerprint
    reconstruction: Reconstruction


def _as_batch(graph: Data) -> Batch:
    return graph if isinstance(graph, Batch) else Batch.from_data_list([graph])


def _unique_pairs(a: Data, b: Data) -> tuple[Batch, Tensor, Tensor]:
    left, right = _as_batch(a).to_data_list(), _as_batch(b).to_data_list()
    if len(left) != len(right) or not left:
        raise ValueError("paired batches must have the same positive graph count")
    graphs = {}
    has_prot_emb = ["protein_embedding" in g for g in left + right]
    if any(has_prot_emb) and not all(has_prot_emb):
        raise ValueError("protein_embedding must be present on all graphs in a batch or none")
    for graph in left + right:
        if any(name not in graph for name in (*GRAPH_TENSORS, "uniprot_id", "sequence")):
            raise ValueError("use build_protein_graph; legacy graphs lack required metadata")
        pid = graph.uniprot_id
        if pid in graphs:
            previous = graphs[pid]
            prot_conflict = (
                "protein_embedding" in graph
                and not torch.equal(graph.protein_embedding, previous.protein_embedding)
            )
            if (graph.sequence != previous.sequence
                    or any(not torch.equal(graph[name], previous[name]) for name in GRAPH_TENSORS)
                    or prot_conflict
                    or getattr(graph, "structure_sha256", None)
                    != getattr(previous, "structure_sha256", None)):
                raise ValueError(f"conflicting graph inputs for {pid}")
        else:
            graphs[pid] = graph
    ids = sorted(graphs)  # Stable sampling order when pair endpoints are swapped.
    indices = {pid: i for i, pid in enumerate(ids)}
    batch = Batch.from_data_list([graphs[pid] for pid in ids])
    a_idx = torch.tensor([indices[g.uniprot_id] for g in left], device=batch.x.device)
    b_idx = torch.tensor([indices[g.uniprot_id] for g in right], device=batch.x.device)
    return batch, a_idx, b_idx


def _contact_samples(graph: Batch, generator=None):
    """Sample noncontacts within each protein, never across batching boundaries.

    Use all unique positives and up to as many negatives. With no positives,
    sample up to N negatives so empty contact graphs still provide supervision.
    The temporary candidate mask is at most 1500 x 1500, never batch-sized.
    """
    for start, end in zip(graph.ptr[:-1].tolist(), graph.ptr[1:].tolist()):
        n = end - start
        edge = graph.spatial_edge_index
        edge = edge[:, (edge[0] >= start) & (edge[0] < end)] - start
        contact = torch.zeros((n, n), dtype=torch.bool, device=graph.x.device)
        contact[edge[0], edge[1]] = True
        positives = torch.triu(contact, diagonal=1).nonzero().T
        negatives = torch.triu(~contact, diagonal=1).nonzero().T
        count = min(negatives.shape[1], positives.shape[1] if positives.shape[1] else n)
        if count:
            order = torch.randperm(negatives.shape[1], device=graph.x.device,
                                   generator=generator)[:count]
            negatives = negatives[:, order]
        pairs = torch.cat((positives, negatives), dim=1) + start
        labels = graph.x.new_zeros(pairs.shape[1])
        labels[:positives.shape[1]] = 1
        yield pairs, labels


class VariationalPPIPredictor(nn.Module):
    """Position-conditioned reconstruction through one Gaussian per protein."""

    def __init__(self, residue_dim: int = 20, positional_dim: int = 16,
                 hidden_dim: int = 64, latent_dim: int = 32,
                 backbone_type: BackboneType = "gcn", dropout: float = 0.2,
                 protein_embedding_dim: int = 0, normalize_pooled: bool = False,
                 feature_fusion: str = "concat"):
        super().__init__()
        if (min(residue_dim, positional_dim, hidden_dim, latent_dim) < 1
                or type(protein_embedding_dim) is not int or protein_embedding_dim < 0):
            raise ValueError("all dimensions must be positive (protein_embedding_dim >= 0)")
        if feature_fusion not in {"concat", "gated_residue"}:
            raise ValueError("feature_fusion must be concat or gated_residue")
        if feature_fusion == "gated_residue" and (residue_dim <= 20 or protein_embedding_dim):
            raise ValueError("gated_residue needs per-residue sequence channels and no protein-level embedding")
        self.config = dict(residue_dim=residue_dim, positional_dim=positional_dim,
                           hidden_dim=hidden_dim, latent_dim=latent_dim,
                           backbone_type=backbone_type, dropout=dropout,
                           protein_embedding_dim=protein_embedding_dim,
                           normalize_pooled=normalize_pooled,
                           feature_fusion=feature_fusion)
        if feature_fusion == "gated_residue":
            self.structure_proj = nn.Sequential(nn.Linear(20 + positional_dim, hidden_dim),
                                                nn.LayerNorm(hidden_dim), nn.ReLU())
            self.sequence_proj = nn.Sequential(nn.LayerNorm(residue_dim - 20),
                                               nn.Linear(residue_dim - 20, hidden_dim), nn.ReLU())
            self.feature_gate = nn.Linear(2 * hidden_dim, hidden_dim)
            nn.init.zeros_(self.feature_gate.weight)
            nn.init.zeros_(self.feature_gate.bias)
        else:
            self.structure_proj = self.sequence_proj = self.feature_gate = None
        backbone_input_dim = hidden_dim if feature_fusion == "gated_residue" else residue_dim + positional_dim
        self.backbone = GNNBackbone(backbone_input_dim, hidden_dim,
                                    backbone_type, dropout)
        if protein_embedding_dim > 0:
            self.protein_proj = nn.Sequential(
                nn.LayerNorm(protein_embedding_dim),
                nn.Linear(protein_embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            pooled_dim = 3 * hidden_dim
        else:
            self.protein_proj = None
            pooled_dim = 2 * hidden_dim
        self.mu_head = nn.Linear(pooled_dim, latent_dim)
        self.logvar_head = nn.Linear(pooled_dim, latent_dim)
        self.residue_decoder = nn.Sequential(nn.Linear(latent_dim + positional_dim, hidden_dim),
                                              nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.feature_decoder = nn.Linear(hidden_dim, residue_dim)
        self.classifier = nn.Sequential(nn.Linear(3 * latent_dim, hidden_dim),
                                         nn.ReLU(), nn.Linear(hidden_dim, 1))

    def encode_proteins(self, graph: Data, *, sample: bool | None = None,
                        generator=None) -> ProteinFingerprint:
        graph = _as_batch(graph)
        required = (*GRAPH_TENSORS, "uniprot_id", "sequence")
        if any(name not in graph for name in required):
            raise ValueError("use build_protein_graph; legacy graphs lack required metadata")
        if (graph.residue_features.shape[1] != self.config["residue_dim"]
                or graph.seq_pe.shape[1] != self.config["positional_dim"]):
            raise ValueError("graph feature dimensions do not match the model")
        if self.config["feature_fusion"] == "gated_residue":
            fused, _ = self.fuse_residue_features(graph)
            graph = graph.clone()
            graph.x = fused
        _, pooled = self.backbone(graph)
        if self.protein_proj is not None:
            prot_dim = self.config["protein_embedding_dim"]
            if ("protein_embedding" not in graph
                    or graph.protein_embedding.ndim != 2
                    or graph.protein_embedding.shape != (pooled.shape[0], prot_dim)):
                raise ValueError("graph protein_embedding dimensions do not match the model")
            pooled = torch.cat((pooled, self.protein_proj(graph.protein_embedding)), dim=-1)
        # Legacy checkpoints omit this option and retain their original logits.
        # New experiments normalize length-dependent sum pooling before latent heads.
        if self.config["normalize_pooled"]:
            pooled = F.layer_norm(pooled, (pooled.shape[-1],))
        mu = self.mu_head(pooled)
        logvar = self.logvar_head(pooled).clamp(-10.0, 10.0)
        sigma = (0.5 * logvar).exp()
        sample = self.training if sample is None else sample
        z = mu + sigma * torch.randn(mu.shape, device=mu.device, dtype=mu.dtype,
                                      generator=generator) if sample else mu
        return ProteinFingerprint(tuple(graph.uniprot_id), mu, logvar, sigma, z)

    def fuse_residue_features(self, graph: Data) -> tuple[Tensor, Tensor]:
        """Project structure and sequence separately, then learn a per-node channel gate."""
        if self.config["feature_fusion"] != "gated_residue":
            raise ValueError("residue feature gate is available only in gated_residue mode")
        structural = self.structure_proj(torch.cat((graph.residue_features[:, :20], graph.seq_pe), dim=-1))
        sequence = self.sequence_proj(graph.residue_features[:, 20:])
        structure_weight = self.feature_gate(torch.cat((structural, sequence), dim=-1)).sigmoid()
        return structure_weight * structural + (1 - structure_weight) * sequence, structure_weight

    def decode_pairs(self, a: ProteinFingerprint, b: ProteinFingerprint) -> Tensor:
        pair = torch.cat((a.z * b.z, (a.z - b.z).abs(), a.sigma + b.sigma), dim=-1)
        return self.classifier(pair).squeeze(-1)

    def reconstruct(self, graph: Batch, fingerprint: ProteinFingerprint,
                    *, generator=None) -> Reconstruction:
        states = self.residue_decoder(torch.cat((fingerprint.z[graph.batch], graph.seq_pe), -1))
        pairs, targets, logits = [], [], []
        for edges, labels in _contact_samples(graph, generator):
            pairs.append(edges)
            targets.append(labels)
            logits.append((states[edges[0]] * states[edges[1]]).sum(-1))
        return Reconstruction(self.feature_decoder(states), graph.residue_features,
                              graph.batch, tuple(logits), tuple(targets), tuple(pairs))

    def forward(self, a: Data, b: Data, *, sample: bool | None = None,
                generator=None) -> PPIOutput:
        graph, a_idx, b_idx = _unique_pairs(a, b)
        fingerprints = self.encode_proteins(graph, sample=sample, generator=generator)
        left, right = fingerprints.select(a_idx), fingerprints.select(b_idx)
        return PPIOutput(self.decode_pairs(left, right), fingerprints, left, right,
                         self.reconstruct(graph, fingerprints, generator=generator))

    @torch.no_grad()
    def predict_uncertainty(self, a: Data, b: Data, *, mc_samples: int = 32,
                            generator=None) -> dict[str, Tensor]:
        """Latent-only probability spread; dropout off, original modes restored."""
        if type(mc_samples) is not int or mc_samples < 2:
            raise ValueError("mc_samples must be an integer >= 2")
        modes = {module: module.training for module in self.modules()}
        self.eval()
        try:
            graph, a_idx, b_idx = _unique_pairs(a, b)
            fp = self.encode_proteins(graph, sample=False)
            probabilities = []
            for _ in range(mc_samples):
                z = fp.mu + fp.sigma * torch.randn(fp.mu.shape, device=fp.mu.device,
                                                   dtype=fp.mu.dtype, generator=generator)
                draw = ProteinFingerprint(fp.uniprot_id, fp.mu, fp.logvar, fp.sigma, z)
                probabilities.append(self.decode_pairs(draw.select(a_idx),
                                                        draw.select(b_idx)).sigmoid())
            samples = torch.stack(probabilities)
            return {"probability_mean": samples.mean(0),
                    "probability_std": samples.std(0, unbiased=False),
                    "sigma_a": fp.sigma[a_idx], "sigma_b": fp.sigma[b_idx]}
        finally:
            for module, training in modes.items():
                module.training = training

    @torch.no_grad()
    def export_fingerprints(self, graph: Data) -> dict[str, dict]:
        """Return detached CPU cache records; never cache sampled z or training state.

        Namespace persistent caches by checkpoint_sha256 AND graph_sha256. ID
        alone is insufficient: changed weights, features or structures invalidate
        fingerprints. This recomputes the posterior using the current model.
        """
        graph, _, _ = _unique_pairs(graph, graph)
        modes = {module: module.training for module in self.modules()}
        self.eval()
        try:
            fp = self.encode_proteins(graph, sample=False)
            checkpoint = hashlib.sha256(repr(sorted(self.config.items())).encode())
            for name, value in sorted(self.state_dict().items()):
                checkpoint.update(name.encode())
                _hash_tensor(checkpoint, value)
            records = {}
            for i, protein in enumerate(graph.to_data_list()):
                source = hashlib.sha256(protein.sequence.encode())
                source.update(getattr(protein, "structure_sha256", "").encode())
                for name in GRAPH_TENSORS:
                    source.update(name.encode())
                    _hash_tensor(source, protein[name])
                if "protein_embedding" in protein:
                    source.update(b"protein_embedding")
                    _hash_tensor(source, protein.protein_embedding)
                records[protein.uniprot_id] = {
                    "uniprot_id": protein.uniprot_id,
                    "mu": fp.mu[i].detach().cpu().clone(),
                    "logvar": fp.logvar[i].detach().cpu().clone(),
                    "sigma": fp.sigma[i].detach().cpu().clone(),
                    "checkpoint_sha256": checkpoint.hexdigest(),
                    "graph_sha256": source.hexdigest(), "schema_version": 1,
                }
            return records
        finally:
            for module, training in modes.items():
                module.training = training


def _hash_tensor(digest, value: Tensor):
    value = value.detach().cpu().contiguous()
    digest.update(str((value.dtype, tuple(value.shape))).encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())


def joint_loss(output: PPIOutput, labels: Tensor, *, beta: float = 0.001,
               recon_weight: float = 1.0) -> dict[str, Tensor]:
    """BCE + beta*KL + recon_weight*(feature MSE + sampled contact BCE).

    KL sums latent dimensions; all auxiliary losses average unique proteins,
    avoiding pair-frequency and protein-length weighting. beta is a regularizer,
    not a calibrated uncertainty control. Log all returned loss components.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (beta, recon_weight)):
        raise ValueError("loss weights must be finite and nonnegative")
    labels = labels.to(device=output.logits.device, dtype=output.logits.dtype)
    if labels.shape != output.logits.shape or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("labels must be binary with the same shape as logits")
    bce = F.binary_cross_entropy_with_logits(output.logits, labels)
    fp, recon = output.fingerprints, output.reconstruction
    kl = 0.5 * (fp.mu.square() + fp.logvar.exp() - 1 - fp.logvar).sum(-1).mean()
    per_node = (recon.features - recon.targets).square().mean(-1, keepdim=True)
    feature = global_mean_pool(per_node, recon.node_batch).mean()
    contact = torch.stack([
        F.binary_cross_entropy_with_logits(logits, targets) if logits.numel()
        else logits.sum()  # Differentiable zero for a singleton graph.
        for logits, targets in zip(recon.contact_logits, recon.contact_targets)
    ]).mean()
    reconstruction = feature + contact
    return {"total": bce + beta * kl + recon_weight * reconstruction,
            "bce": bce, "kl": kl, "feature": feature, "contact": contact,
            "reconstruction": reconstruction}

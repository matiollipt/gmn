"""Deterministic residue-neighborhood PPI representations (cache schema 1).

Neighborhoods are spatial sets, not graph-isomorphism classes or binding sites.
The GCN runs on the full protein before pooling, so each local descriptor also
contains information propagated through the full residue graph.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import torch
from torch import nn
from torch_geometric.data import Batch

from gmn.variational_ppi import GNNBackbone, GRAPH_TENSORS, _hash_tensor

SCHEMA_VERSION = 1
BRANCHES = ("structure", "sequence", "context")


@dataclass(frozen=True)
class FingerprintConfig:
    structural_dim: int = 128
    sequence_dim: int = 1024
    positional_dim: int = 16
    projection_hidden: int = 256
    projection_dim: int = 128
    dropout: float = 0.1
    radii: tuple[float, ...] = (8., 12., 16.)
    graph_radius: float = 8.
    embedding_model: str = "Rostlab/prot_bert"
    embedding_revision: str = "main"
    tokenization_version: str = "full-sequence-space-separated-v1"
    modalities: tuple[str, ...] = BRANCHES
    equal_weights: bool = False
    feature_dropout: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "radii", tuple(self.radii))
        object.__setattr__(self, "modalities", tuple(self.modalities))
        if min(self.structural_dim, self.sequence_dim, self.positional_dim,
               self.projection_hidden, self.projection_dim) < 1:
            raise ValueError("dimensions must be positive")
        if not self.radii or len(set(self.radii)) != len(self.radii) or any(
                not math.isfinite(r) or r <= 0 for r in (*self.radii, self.graph_radius)):
            raise ValueError("radii must be finite, positive and unique")
        if not 0 <= self.dropout < 1 or not 0 <= self.feature_dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if not self.modalities or not set(self.modalities) <= set(BRANCHES):
            raise ValueError("unknown or empty modalities")
        # Global context includes BOTH modalities; exclude it in single-modality runs.
        if "context" in self.modalities and not {"structure", "sequence"} <= set(self.modalities):
            raise ValueError("global context requires both structure and sequence")

    def upstream(self):
        """Projection widths and downstream ablations intentionally do not enter the key."""
        names = ("structural_dim", "sequence_dim", "positional_dim", "radii",
                 "graph_radius", "embedding_model", "embedding_revision", "tokenization_version")
        return {k: asdict(self)[k] for k in names}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_hash(value):
    h = hashlib.sha256()
    _hash_tensor(h, value)
    return h.hexdigest()


def encoder_hash(encoder):
    h = hashlib.sha256()
    for name, value in sorted(encoder.state_dict().items()):
        h.update(name.encode())
        _hash_tensor(h, value)
    return h.hexdigest()


def validate_graph(graph, config):
    n = graph.num_nodes
    if not n or any(k not in graph for k in (*GRAPH_TENSORS, "sequence", "uniprot_id")):
        raise ValueError("a validated residue graph with sequence mapping is required")
    if (graph.x.shape != (n, 20 + config.positional_dim)
            or graph.pos.shape != (n, 3) or graph.seq_pos.shape != (n,)
            or graph.seq_pos.dtype != torch.long
            or len(torch.unique(graph.seq_pos)) != n
            or graph.seq_pos.min() < 0 or graph.seq_pos.max() >= len(graph.sequence)):
        raise ValueError("invalid graph dimensions or sequence mapping")
    if any(not torch.isfinite(graph[k]).all() for k in GRAPH_TENSORS):
        raise ValueError("nonfinite graph input")
    if graph.edge_index.numel() and (graph.edge_index.min() < 0 or graph.edge_index.max() >= n):
        raise ValueError("invalid graph edge indices")
    distances = (graph.pos[graph.edge_index[0]] - graph.pos[graph.edge_index[1]]).norm(dim=-1)
    if not torch.allclose(distances, graph.edge_attr[:, 0], atol=1e-4):
        raise ValueError("coordinates changed: rebuild connectivity and edge distances")


def neighborhoods(pos, seq_pos, radii=(8., 12., 16.)):
    """CSR membership, in node order; sequence indices may be noncontiguous.

    Strict C-alpha distance < radius (Å), with the central residue always present.
    Temporary distance memory is bounded by one protein, never a pair batch.
    """
    if (pos.ndim != 2 or pos.shape != (len(seq_pos), 3) or not len(pos)
            or not torch.isfinite(pos).all() or len(torch.unique(seq_pos)) != len(pos)):
        raise ValueError("invalid coordinates or sequence mapping")
    distance = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    result = []
    for radius in radii:
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive")
        mask = distance < radius
        mask.fill_diagonal_(True)
        centers, members = mask.nonzero(as_tuple=True)
        offsets = torch.cat((seq_pos.new_zeros(1), mask.sum(1).cumsum(0)))
        result.append(dict(radius=float(radius), offsets=offsets, members=members,
                           centers=centers, sequence_members=seq_pos[members]))
    return result


def neighborhood_descriptors(residues, membership):
    means = []
    for m in membership:
        sums = torch.zeros_like(residues).index_add(0, m["centers"], residues[m["members"]])
        mean = sums / torch.diff(m["offsets"]).to(residues.dtype)[:, None]
        means.append(torch.cat((residues, mean), -1))
    return torch.stack(means, 1)  # [residues, scales, 2*channels]


class StructuralPredictor(nn.Module):
    """Stage-one full-protein GCN and temporary symmetric structure-only head."""
    def __init__(self, config=FingerprintConfig()):
        super().__init__()
        self.config = config
        self.encoder = GNNBackbone(20 + config.positional_dim, config.structural_dim,
                                   "gcn", config.dropout)
        self.classifier = nn.Sequential(nn.Linear(4 * config.structural_dim, config.projection_hidden),
                                        nn.GELU(), nn.Linear(config.projection_hidden, 1))

    def forward(self, graphs, left, right):
        batch = Batch.from_data_list(graphs)
        residues, _ = self.encoder(batch)
        fingerprints = torch.stack([torch.cat((r.mean(0), r.amax(0)))
                                    for r in residues.split(torch.diff(batch.ptr).tolist())])
        a, b = fingerprints[left], fingerprints[right]
        return self.classifier(torch.cat((a * b, (a-b).abs()), -1)).squeeze(-1)


def provenance(graph, sequence_embedding, encoder_id, config, embedding_id):
    validate_graph(graph, config)
    graph_content = {k: tensor_hash(graph[k]) for k in GRAPH_TENSORS}
    return dict(schema_version=SCHEMA_VERSION, protein_id=graph.uniprot_id,
                sequence_sha256=hashlib.sha256(graph.sequence.encode()).hexdigest(),
                structure_sha256=getattr(graph, "structure_sha256", tensor_hash(graph.pos)),
                graph_sha256=digest_json(graph_content), encoder_sha256=encoder_id,
                embedding_sha256=tensor_hash(sequence_embedding), embedding_id=embedding_id,
                upstream=config.upstream())


@torch.no_grad()
def build_record(graph, sequence_embedding, encoder, config, embedding_id, *, encoder_id=None):
    """Encode once in evaluation mode; freeze is explicit and permanent for stage two."""
    encoder.eval().requires_grad_(False)
    device = next(encoder.parameters()).device
    graph = graph.clone().to(device)
    full_sequence = torch.as_tensor(sequence_embedding, device=device, dtype=torch.float32)
    if (full_sequence.shape != (len(graph.sequence), config.sequence_dim)
            or not torch.isfinite(full_sequence).all()):
        raise ValueError("expected finite full-sequence residue embeddings")
    prov = provenance(graph, full_sequence, encoder_id or encoder_hash(encoder), config, embedding_id)
    structural, _ = encoder(Batch.from_data_list([graph]))
    aligned = full_sequence[graph.seq_pos]
    membership = neighborhoods(graph.pos, graph.seq_pos, config.radii)
    record = dict(provenance=prov, sequence=graph.sequence, seq_pos=graph.seq_pos,
                  residue_ids=[graph.sequence[i] for i in graph.seq_pos.tolist()],
                  pos=graph.pos, structural_residues=structural, sequence_residues=aligned,
                  structure=neighborhood_descriptors(structural, membership),
                  sequence_features=neighborhood_descriptors(aligned, membership),
                  context=torch.cat((structural.mean(0), full_sequence.mean(0))),
                  membership=membership)
    return map_tensors(record, lambda x: x.detach().cpu().clone())


def map_tensors(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [map_tensors(v, fn) for v in value]
    return value


def validate_record(record, expected=None):
    try:
        p = record["provenance"]
        required_provenance = ("protein_id", "sequence_sha256", "structure_sha256", "graph_sha256",
                               "encoder_sha256", "embedding_sha256", "embedding_id")
        if any(not isinstance(p.get(k), str) or not p[k] for k in required_provenance):
            raise ValueError("incomplete cache provenance")
        c = p["upstream"]
        n, s, h, e = len(record["seq_pos"]), len(c["radii"]), c["structural_dim"], c["sequence_dim"]
        shapes = dict(structure=(n, s, 2*h), sequence_features=(n, s, 2*e),
                      context=(h+e,), structural_residues=(n, h), sequence_residues=(n, e), pos=(n, 3))
        if p["schema_version"] != SCHEMA_VERSION or not n:
            raise ValueError("schema or empty record")
        if expected is not None and digest_json(p) != digest_json(expected):
            raise ValueError("incompatible provenance")
        if hashlib.sha256(record["sequence"].encode()).hexdigest() != p["sequence_sha256"]:
            raise ValueError("sequence mismatch")
        seq_pos = record["seq_pos"]
        if (seq_pos.dtype != torch.long or len(torch.unique(seq_pos)) != n
                or seq_pos.min() < 0 or seq_pos.max() >= len(record["sequence"])):
            raise ValueError("invalid residue mapping")
        if record["residue_ids"] != [record["sequence"][i] for i in seq_pos.tolist()]:
            raise ValueError("residue identity mismatch")
        for key, shape in shapes.items():
            if tuple(record[key].shape) != shape or not torch.isfinite(record[key]).all():
                raise ValueError(f"invalid {key}")
        if len(record["membership"]) != s:
            raise ValueError("incomplete membership")
        # Validate sparse membership without rebuilding a dense distance matrix on
        # every lazy read. Shard hashes protect the generated geometric contents.
        for radius, m in zip(c["radii"], record["membership"]):
            offsets, members, centers = m["offsets"], m["members"], m["centers"]
            if (m["radius"] != radius or offsets.dtype != torch.long or members.dtype != torch.long
                    or offsets.shape != (n+1,) or offsets[0] != 0 or offsets[-1] != len(members)
                    or not (torch.diff(offsets) > 0).all() or members.min() < 0 or members.max() >= n
                    or not torch.equal(centers, torch.repeat_interleave(torch.arange(n), torch.diff(offsets)))
                    or not torch.equal(m["sequence_members"], seq_pos[members])
                    or not torch.equal(torch.unique(centers[centers == members]), torch.arange(n))):
                raise ValueError("invalid membership")
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("incomplete cache record") from error


class Projection(nn.Sequential):
    def __init__(self, input_dim, config):
        super().__init__(nn.Linear(input_dim, config.projection_hidden), nn.GELU(),
                         nn.Dropout(config.dropout), nn.Linear(config.projection_hidden, config.projection_dim),
                         nn.LayerNorm(config.projection_dim))


class FusionPredictor(nn.Module):
    """Stage-two projections and gates; no upstream encoder parameters are owned here."""
    def __init__(self, config=FingerprintConfig()):
        super().__init__()
        self.config = config
        self.expected_encoder_id = None
        self.expected_embedding_id = None
        h, e, d = config.structural_dim, config.sequence_dim, config.projection_dim
        self.projections = nn.ModuleList([Projection(2*h, config), Projection(2*e, config),
                                          Projection(h+e, config)])
        self.modality_gates = nn.ModuleList([nn.Linear(3*d, 3) for _ in config.radii])
        self.scale_gate = nn.Linear(d * len(config.radii), len(config.radii))
        self.classifier = nn.Sequential(nn.Linear(4*d, config.projection_hidden), nn.GELU(),
                                        nn.Dropout(config.dropout), nn.Linear(config.projection_hidden, 1))

    def encode(self, record, *, remove=(), remove_scales=(), allow_structural_intervention=False):
        c = self.config
        device = next(self.parameters()).device
        p = record["provenance"]
        if ((self.expected_encoder_id is not None and p["encoder_sha256"] != self.expected_encoder_id)
                or (self.expected_embedding_id is not None and p["embedding_id"] != self.expected_embedding_id)):
            raise ValueError("record comes from a different upstream encoder")
        expected = c.upstream()
        ignored = {"radii", "graph_radius"} if allow_structural_intervention else {"radii"}
        if any(digest_json(expected[k]) != digest_json(p["upstream"][k]) for k in expected if k not in ignored):
            raise ValueError("incompatible upstream configuration; structural interventions require explicit opt-in")
        # Supports a single-scale ablation using an existing multiscale cache.
        available = record["provenance"]["upstream"]["radii"]
        indices = [list(available).index(r) for r in c.radii]
        raw = [record["structure"][:, indices].to(device),
               record["sequence_features"][:, indices].to(device), record["context"].to(device)]
        n, s = raw[0].shape[:2]
        projected = [self.projections[i](raw[i]) for i in range(3)]
        projected[2] = projected[2].expand(n, s, -1)
        active = torch.tensor([b in c.modalities and b not in remove for b in BRANCHES], device=device)
        scales = torch.tensor([r not in remove_scales for r in c.radii], device=device)
        if not active.any() or not scales.any():
            raise ValueError("cannot remove every modality or scale")
        if self.training and c.feature_dropout:
            keep = torch.rand(3, device=device) >= c.feature_dropout
            if (active & keep).any():
                active &= keep
        # Remove inputs before gate computation too: no hidden branch leakage.
        stack = torch.stack(projected, 2) * active[None, None, :, None]
        flat = stack.flatten(2)
        logits = torch.stack([gate(flat[:, i]) for i, gate in enumerate(self.modality_gates)], 1)
        if c.equal_weights:
            logits = torch.zeros_like(logits)
        weights = logits.masked_fill(~active[None, None], -torch.inf).softmax(-1)
        fused = (stack * weights[..., None]).sum(2) * scales[None, :, None]
        scale_logits = self.scale_gate(fused.flatten(1))
        if c.equal_weights:
            scale_logits = torch.zeros_like(scale_logits)
        scale_weights = scale_logits.masked_fill(~scales, -torch.inf).softmax(-1)
        residues = (fused * scale_weights[..., None]).sum(1)
        fingerprint = torch.cat((residues.mean(0), residues.amax(0)))
        return fingerprint, dict(modality_weights=weights, scale_weights=scale_weights,
                                 residues=residues, projected=stack)

    def forward(self, records, left, right, **mask):
        if len({(r["provenance"]["encoder_sha256"], r["provenance"]["embedding_id"]) for r in records}) != 1:
            raise ValueError("mixed upstream encoders in a protein batch")
        fingerprints = torch.stack([self.encode(r, **mask)[0] for r in records])
        a, b = fingerprints[left], fingerprints[right]
        return self.classifier(torch.cat((a*b, (a-b).abs()), -1)).squeeze(-1)

    @torch.no_grad()
    def predict(self, records, left, right, **mask):
        self.eval()
        return self(records, left, right, **mask).sigmoid()

    @torch.no_grad()
    def export(self, record):
        self.eval()
        fingerprint, _ = self.encode(record)
        return dict(fingerprint=fingerprint.cpu(), seq_pos=record["seq_pos"].clone(),
                    residue_ids=list(record["residue_ids"]), membership=map_tensors(
                        record["membership"], lambda x: x.clone()), provenance=record["provenance"],
                    model_sha256=encoder_hash(self), config=asdict(self.config))

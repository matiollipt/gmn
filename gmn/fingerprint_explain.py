"""Model sensitivities, not causal evidence or supervised interface predictions."""
from __future__ import annotations

import torch

from gmn.progress import progress
from gmn.fingerprint import build_record, map_tensors
from gmn.variational_ppi import build_protein_graph


def mask_neighborhoods(record, indices, *, scales=None):
    """Zero cached local descriptors at selected central residues; context stays fixed.

    These are feature interventions, not residue deletions or physical mutations.
    All inputs are cloned so disk and in-memory originals remain unchanged.
    """
    changed = map_tensors(record, lambda x: x.clone())
    selected = list(range(len(record["membership"]))) if scales is None else list(scales)
    for key in ("structure", "sequence_features"):
        for scale in selected:
            changed[key][indices, scale] = 0
    return changed


def explain_pair(model, a, b, *, seed=42, mask_fraction=.2, random_repeats=20):
    """Input×gradient magnitudes, gates, branch removal and ranked/random masking.

    Results retain central sequence positions, residue identities and complete
    neighborhood memberships. Random controls use the same number of centers.
    """
    if not 0 < mask_fraction <= 1 or random_repeats < 1:
        raise ValueError("invalid masking controls")
    model.eval()
    device = next(model.parameters()).device
    inputs = [map_tensors(r, lambda x: x.detach().clone().to(device)) for r in (a, b)]
    leaves = []
    for record in inputs:
        for name in ("structure", "sequence_features", "context"):
            record[name].requires_grad_(True)
            leaves.append(record[name])
    logit = model(inputs, [0], [1])[0]
    gradients = torch.autograd.grad(logit, leaves)
    explanations = []
    with torch.no_grad():
        for side, record in enumerate(inputs):
            _, details = model.encode(record)
            local = [(gradients[side*3+i] * leaves[side*3+i]).abs().sum(-1) for i in (0, 1)]
            sensitivity = local[0] + local[1]  # [central residue, scale]
            explanations.append(dict(protein_id=record["provenance"]["protein_id"],
                seq_pos=record["seq_pos"], residue_ids=record["residue_ids"],
                membership=record["membership"], neighborhood_sensitivity=sensitivity,
                residue_sensitivity=sensitivity.sum(-1), modality_weights=details["modality_weights"],
                scale_weights=details["scale_weights"],
                context_sensitivity=(gradients[side*3+2]*leaves[side*3+2]).abs().sum()))
        branch_removal = {}
        if len(model.config.modalities) > 1:
            for branch in progress(model.config.modalities, desc="Explain pair | remove modalities", unit="modality", item_label=str):
                branch_removal[branch] = float(model(inputs, [0], [1], remove=(branch,))[0] - logit)
        scale_removal = {}
        if len(model.config.radii) > 1:
            for radius in progress(model.config.radii, desc="Explain pair | remove scales", unit="scale", item_label=lambda value: f"{value:g} Å"):
                scale_removal[str(radius)] = float(model(inputs, [0], [1], remove_scales=(radius,))[0] - logit)
        generator = torch.Generator().manual_seed(seed)
        controls = []
        for side in range(2):
            n = len(inputs[side]["seq_pos"])
            count = max(1, int(n * mask_fraction))
            top = explanations[side]["residue_sensitivity"].argsort(descending=True, stable=True)[:count]
            for mode in ("top", "random"):
                for repeat in progress(range(random_repeats if mode == "random" else 1),
                                       desc=f"Protein {side + 1} | {mode} neighborhood masking", unit="draw"):
                    indices = top if mode == "top" else torch.randperm(n, generator=generator)[:count].to(device)
                    changed = list(inputs)
                    changed[side] = mask_neighborhoods(inputs[side], indices)
                    score = model(changed, [0], [1])[0]
                    controls.append(dict(side=side, mode=mode, repeat=repeat, count=count,
                        sequence_positions=inputs[side]["seq_pos"][indices].tolist(),
                        logit_change=float(score-logit)))
    return map_tensors(dict(logit=float(logit.detach()), probability=float(logit.detach().sigmoid()),
        proteins=explanations, branch_removal=branch_removal, scale_removal=scale_removal,
        masking=controls, random_seed=seed), lambda x: x.detach().cpu())


def structural_intervention(graph, full_sequence_embedding, encoder, config, embedding_id,
                            *, coords=None, radius=None):
    """Rebuild edges/distances and recompute the GCN after a geometry intervention.

    This entry point requires a complete aligned sequence. Partial mappings can
    still be cached/explained, but must be rebuilt by their original graph adapter.
    """
    from dataclasses import replace
    if not torch.equal(graph.seq_pos.cpu(), torch.arange(len(graph.sequence))):
        raise ValueError("rebuild partial/permuted graphs with their original mapping adapter")
    changed_config = config if radius is None else replace(config, graph_radius=radius)
    rebuilt = build_protein_graph(graph.uniprot_id, graph.sequence,
        graph.pos if coords is None else coords, positional_dim=config.positional_dim,
        radius=changed_config.graph_radius)
    return build_record(rebuilt, full_sequence_embedding, encoder, changed_config, embedding_id)

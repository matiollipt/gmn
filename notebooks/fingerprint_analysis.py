"""Shared notebook analyses; modeling/training live in gmn, not notebook cells."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gmn.fingerprint import BRANCHES, provenance
from gmn.fingerprint_cache import (
    FingerprintCache,
    ShardedCache,
    validate_embedding,
    embedding_identity,
)
from gmn.fingerprint_demo import offline_run
from gmn.fingerprint_training import (
    LocalGraphs,
    audit_splits,
    eligible_cohort,
    load_checkpoint,
    load_splits,
    TrainingConfig,
    validate_fusion_source,
    split_manifest,
)
from gmn.progress import progress
from gmn.paths import FINGERPRINT_CACHE_DIR, FINGERPRINT_RUN_DIR, ALPHAFOLD_DIR


def workflow(
    output,
    *,
    offline=True,
    full_training=False,
    generate_cache=False,
    generate_embeddings=False,
    allow_download=False,
    device="auto",
    embedding_batch_size=8,
    max_batch_tokens=4096,
    split_dir=None,
    run_dir=None,
):
    if offline:
        return offline_run(output)
    from scripts.train_fingerprint import main

    if generate_embeddings and not generate_cache:
        raise ValueError(
            "embedding generation requires the explicit cache-generation control"
        )
    run_dir = Path(run_dir) if run_dir is not None else FINGERPRINT_RUN_DIR
    shared = ["--output", str(run_dir), "--device", device, "--embedding-batch-size", str(embedding_batch_size),
              "--max-batch-tokens", str(max_batch_tokens)]
    if split_dir is not None:
        shared.extend(["--split-dir", str(split_dir)])
    if full_training:
        main(["structural", *shared])
    if generate_cache:
        options = ["cache", *shared]
        if generate_embeddings:
            options.append("--generate-embeddings")
        if allow_download:
            options.append("--allow-download")
        main(options)
    if full_training:
        main(["fusion", *shared])
    structural, stage1 = load_checkpoint(
        run_dir / "structural" / "checkpoint.pt"
    )
    structural.encoder.eval().requires_grad_(False)
    model, stage2 = load_checkpoint(run_dir / "fusion" / "checkpoint.pt")
    config = model.config
    raw = load_splits(
        {name: Path(split_dir) / f"{name}.csv" for name in ("train", "val", "test")}
        if split_dir is not None else None
    )
    _, sequences = audit_splits(raw)
    if stage2.get("source_split_manifest") != split_manifest(raw):
        raise ValueError("source splits have changed since fusion training")
    graphs = LocalGraphs(sequences, config)
    embeddings = ShardedCache(
        FINGERPRINT_CACHE_DIR / "sequence", validator=validate_embedding
    )
    splits, eligibility = eligible_cohort(raw, graphs, embeddings, config)
    cache = FingerprintCache(FINGERPRINT_CACHE_DIR / stage1["encoder_sha256"])
    ids = set().union(
        *(set(f.InteractorA) | set(f.InteractorB) for f in splits.values())
    )
    validate_fusion_source(cache, config, stage1["encoder_sha256"], ids)
    for pid in progress(
        sorted(ids),
        desc="Load and verify protein records",
        unit="protein",
        item_label=str,
    ):
        emb = embeddings[pid]
        cache.get_valid(
            pid,
            provenance(
                graphs[pid],
                emb["residues"],
                stage1["encoder_sha256"],
                config,
                embedding_identity(emb),
            ),
        )
    if stage2["upstream"]["cache_id"] != cache.identifier:
        raise ValueError("cache index changed since fusion training")
    return dict(
        config=config,
        training=TrainingConfig(**stage2["training"]),
        graphs=graphs,
        embeddings=embeddings,
        splits=splits,
        raw_splits=raw,
        eligibility=eligibility,
        structural=structural,
        model=model,
        cache=cache,
        stage1=stage1,
        stage2=stage2,
        predictions=pd.read_csv(
            run_dir / "fusion" / "test_predictions.csv"
        ),
    )


def neighborhood_tables(cache, ids):
    rows, overlaps = [], []
    for pid in progress(
        ids, desc="Inspect cached protein neighborhoods", unit="protein", item_label=str
    ):
        record = cache[pid]
        for s, membership in enumerate(record["membership"]):
            offsets = membership["offsets"]
            for center, size in enumerate(torch.diff(offsets).tolist()):
                members = set(
                    membership["sequence_members"][
                        offsets[center] : offsets[center + 1]
                    ].tolist()
                )
                rows.append(
                    dict(
                        protein_id=pid,
                        seq_pos=int(record["seq_pos"][center]),
                        radius=membership["radius"],
                        size=size,
                    )
                )
                if s:
                    previous = record["membership"][s - 1]
                    lo, hi = previous["offsets"][center : center + 2]
                    prev_members = set(previous["sequence_members"][lo:hi].tolist())
                    overlaps.append(
                        dict(
                            protein_id=pid,
                            seq_pos=int(record["seq_pos"][center]),
                            scale_pair=f'{previous["radius"]:g}–{membership["radius"]:g} Å',
                            jaccard=len(members & prev_members)
                            / len(members | prev_members),
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(overlaps)


@torch.no_grad()
def magnitudes(model, cache, ids):
    model.eval()
    rows = []
    for pid in progress(
        ids, desc="Measure branch magnitudes", unit="protein", item_label=str
    ):
        record = cache[pid]
        for branch, projection, key in zip(
            BRANCHES, model.projections, ("structure", "sequence_features", "context")
        ):
            raw = record[key]
            projected = projection(raw)
            rows.append(
                dict(
                    protein_id=pid,
                    branch=branch,
                    raw_rms=float(raw.square().mean().sqrt()),
                    projected_rms=float(projected.square().mean().sqrt()),
                )
            )
    return pd.DataFrame(rows)


def confidence_table(ids, *, offline):
    if offline:
        return pd.DataFrame(columns=["protein_id", "seq_pos", "plddt"])
    from Bio.PDB import PDBParser

    rows = []
    for pid in progress(
        ids, desc="Read structure confidence", unit="protein", item_label=str
    ):
        structure = PDBParser(QUIET=True).get_structure(
            pid, ALPHAFOLD_DIR / f"{pid}.pdb"
        )
        for position, residue in enumerate(
            r for r in structure.get_residues() if "CA" in r
        ):
            rows.append(
                dict(protein_id=pid, seq_pos=position, plddt=residue["CA"].bfactor)
            )
    return pd.DataFrame(rows)


def export_explanation(explanation, output):
    output = Path(output)
    rows = []
    for side, protein in enumerate(explanation["proteins"]):
        for center, position in enumerate(protein["seq_pos"].tolist()):
            for scale, membership in enumerate(protein["membership"]):
                start, end = membership["offsets"][center : center + 2]
                row = dict(
                    side=side,
                    protein_id=protein["protein_id"],
                    seq_pos=position,
                    residue=protein["residue_ids"][center],
                    radius=membership["radius"],
                    member_sequence_positions=json.dumps(
                        membership["sequence_members"][start:end].tolist()
                    ),
                    sensitivity=float(
                        protein["neighborhood_sensitivity"][center, scale]
                    ),
                    scale_weight=float(protein["scale_weights"][center, scale]),
                    context_sensitivity=float(protein["context_sensitivity"]),
                )
                row.update(
                    {
                        branch
                        + "_weight": float(
                            protein["modality_weights"][center, scale, i]
                        )
                        for i, branch in enumerate(BRANCHES)
                    }
                )
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / "explanation_neighborhoods.csv", index=False)
    pd.DataFrame(explanation["masking"]).to_csv(
        output / "masking_controls.csv", index=False
    )
    torch.save(explanation, output / "explanation.pt")
    return table

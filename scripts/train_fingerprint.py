"""Three operations: structural training, frozen cache generation, fusion training.

Run `uv run scripts/train_fingerprint.py --help`. No downloads by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gmn.fingerprint import (
    FingerprintConfig,
    StructuralPredictor,
    FusionPredictor,
    provenance,
)
from gmn.fingerprint_cache import (
    FingerprintCache,
    ShardedCache,
    ProtBERTResidues,
    build_cache,
    build_sequence_cache,
    validate_embedding,
    embedding_identity,
)
from gmn.fingerprint_training import (
    TrainingConfig,
    LocalGraphs,
    audit_splits,
    eligible_cohort,
    fit,
    load_checkpoint,
    load_splits,
    save_run,
    seed_everything,
    validate_fusion_source,
    compare_variants,
    benchmark_two_stage,
    split_manifest,
)
from gmn.paths import FINGERPRINT_CACHE_DIR, FINGERPRINT_RUN_DIR
from gmn.embedding_batches import resolve_embedding_device


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("structural", "cache", "fusion"))
    parser.add_argument("--config", type=Path, help="JSON FingerprintConfig overrides")
    parser.add_argument("--output", type=Path, default=FINGERPRINT_RUN_DIR)
    parser.add_argument("--split-dir", type=Path, help="Directory with train.csv, val.csv and test.csv for an isolated experiment")
    parser.add_argument("--cache-dir", type=Path, default=FINGERPRINT_CACHE_DIR)
    parser.add_argument("--structural-checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Auto prefers CUDA; explicit CUDA fails when unavailable")
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=4096,
                        help="maximum padded ProtBERT tokens per batch; one long protein may exceed it")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--structural-lr", type=float, default=1e-3)
    parser.add_argument("--fusion-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-metric", choices=("roc_auc", "average_precision"),
                        default="average_precision", help="Validation metric used to select each stage checkpoint")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--generate-embeddings", action="store_true")
    parser.add_argument(
        "--compare-variants",
        action="store_true",
        help="matched fusion comparisons, seeds 42/43/44",
    )
    parser.add_argument(
        "--benchmark-two-stage",
        action="store_true",
        help="retrain both stages for seeds 42/43/44",
    )
    parser.add_argument("--max-shard-mb", type=int, default=64)
    parser.add_argument("--memory-mb", type=int, default=128)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = resolve_embedding_device(args.device)
    config = FingerprintConfig(
        **(json.loads(args.config.read_text()) if args.config else {})
    )
    training = TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        structural_lr=args.structural_lr,
        fusion_lr=args.fusion_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        selection_metric=args.selection_metric,
    )
    seed_everything(args.seed)
    splits = load_splits(
        {name: args.split_dir / f"{name}.csv" for name in ("train", "val", "test")}
        if args.split_dir else None
    )
    integrity, sequences = audit_splits(splits)
    if not sequences:
        raise ValueError(
            "SequenceA/SequenceB columns are required for validated structure and embedding alignment"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "input_audit.json").write_text(json.dumps(integrity, indent=2))
    options = dict(
        max_shard_bytes=args.max_shard_mb * 1024**2,
        memory_bytes=args.memory_mb * 1024**2,
    )
    checkpoint_path = (
        args.structural_checkpoint or args.output / "structural" / "checkpoint.pt"
    )
    if args.operation != "structural":
        structural, upstream = load_checkpoint(checkpoint_path, device=device)
        if not isinstance(structural, StructuralPredictor):
            raise ValueError("expected a structural checkpoint")
        # Model/graph/embedding upstream settings come from the selected encoder.
        # Explicit config may change downstream projections but not upstream identities.
        if args.config and config.upstream() != structural.config.upstream():
            raise ValueError(
                "config changes upstream inputs; train/generate a compatible cache first"
            )
        if not args.config:
            config = structural.config
        if upstream.get(
            "source_split_manifest", upstream["split_manifest"]
        ) != split_manifest(splits):
            raise ValueError("source splits changed since structural training")
    graphs = LocalGraphs(sequences, config)
    if args.operation == "structural":
        cohort, audit = eligible_cohort(splits, graphs)
        (args.output / "structure_eligibility.json").write_text(
            json.dumps(audit, indent=2)
        )
        model = StructuralPredictor(config).to(device)
        checkpoint = fit(model, cohort, graphs, training)
        checkpoint["source_split_manifest"] = split_manifest(splits)
        checkpoint["eligibility"] = audit
        # Test evaluation is deferred until the complete two-stage pipeline is selected.
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        print(
            json.dumps(
                dict(
                    checkpoint=str(checkpoint_path),
                    selected_epoch=checkpoint["selected_epoch"],
                    validation=checkpoint["validation_metrics"],
                ),
                indent=2,
            )
        )
        return
    sequence_dir = args.cache_dir / "sequence"
    if args.operation == "cache" and args.generate_embeddings:
        _, structure_audit = eligible_cohort(splits, graphs, config=config)
        valid_sequences = {
            row["protein_id"]: sequences[row["protein_id"]]
            for row in structure_audit["proteins"]
            if row["eligible"]
        }
        (args.output / "cache_structure_eligibility.json").write_text(
            json.dumps(structure_audit, indent=2)
        )
        if not valid_sequences:
            raise ValueError("no structure-eligible sequences to embed")
        provider = ProtBERTResidues(
            config, allow_download=args.allow_download, device=device.type,
            batch_size=args.embedding_batch_size, max_batch_tokens=args.max_batch_tokens,
        )
        build_sequence_cache(valid_sequences, provider, sequence_dir, **options)
    sequence_cache = ShardedCache(sequence_dir, validator=validate_embedding, **options)
    cohort, audit = eligible_cohort(splits, graphs, sequence_cache, config)
    (args.output / "fusion_eligibility.json").write_text(json.dumps(audit, indent=2))
    eligible_ids = {row["protein_id"] for row in audit["proteins"] if row["eligible"]}
    if not eligible_ids:
        raise ValueError(
            "no eligible proteins; inspect fusion_eligibility.json or generate provenance-backed embeddings"
        )
    eligible_graphs = LocalGraphs(
        {pid: sequences[pid] for pid in sorted(eligible_ids)}, config
    )
    cache_dir = args.cache_dir / upstream["encoder_sha256"]
    if args.operation == "cache":
        _, report = build_cache(
            eligible_graphs,
            sequence_cache,
            structural.encoder,
            config,
            cache_dir,
            **options,
        )
        report["eligibility"] = audit
        (args.output / "cache_build.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {k: v for k, v in report.items() if k != "eligibility"}, indent=2
            )
        )
        return
    cache = FingerprintCache(cache_dir, **options)
    validate_fusion_source(cache, config, upstream["encoder_sha256"], eligible_ids)
    # Recheck source hashes instead of trusting accession-only lookup.
    for pid in sorted(eligible_ids):
        emb = sequence_cache[pid]
        expected = provenance(
            eligible_graphs[pid],
            emb["residues"],
            upstream["encoder_sha256"],
            config,
            embedding_identity(emb),
        )
        cache.get_valid(pid, expected)
    if args.benchmark_two_stage:
        benchmark_two_stage(
            cohort,
            eligible_graphs,
            sequence_cache,
            config,
            training,
            args.output / "benchmark",
        )
    elif args.compare_variants:
        compare_variants(
            cohort,
            cache,
            config,
            training,
            args.output / "comparisons",
            encoder_id=upstream["encoder_sha256"],
        )
    else:
        model = FusionPredictor(config).to(device)
        checkpoint = fit(
            model,
            cohort,
            cache,
            training,
            upstream=dict(
                encoder_sha256=upstream["encoder_sha256"],
                cache_id=cache.identifier,
                structural_checkpoint=str(checkpoint_path),
            ),
        )
        checkpoint["source_split_manifest"] = split_manifest(splits)
        checkpoint["eligibility"] = audit
        save_run(args.output / "fusion", model, checkpoint, cohort, cache)
        print(json.dumps(checkpoint["test_metrics"], indent=2))


if __name__ == "__main__":
    main()

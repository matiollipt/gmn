"""Reproducible, label-stratified subsets of the canonical PPI splits."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from gmn.paths import INTERIM_DATA_DIR, TEST_FILE, TRAIN_FILE, VAL_FILE

SOURCE_SPLITS = {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}
SAMPLE_DIR = INTERIM_DATA_DIR / "ppi_10pct_seed42"
COMMON_DIR = SAMPLE_DIR / "common_cached"
QUICK_DIR = SAMPLE_DIR / "quick_64"
DUAL_QUICK_DIR = SAMPLE_DIR / "dual_stream_quick_16"


def _pair_key(row) -> str:
    return "\0".join(sorted((row.InteractorA, row.InteractorB)))


def sample_splits(sources=SOURCE_SPLITS, *, fraction=0.1, seed=42):
    """Keep approximately ``fraction`` of each label in each original split.

    Hash ranking is independent of CSV row order. Existing split membership is
    preserved; no validation or test pair enters the training optimizer.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    sampled, report = {}, {}
    for name, source in sources.items():
        frame = pd.read_csv(source)
        required = {"InteractorA", "InteractorB", "Label"}
        if not required <= set(frame) or frame.Label.isna().any() or not frame.Label.isin([0, 1]).all():
            raise ValueError(f"{name} needs InteractorA, InteractorB and binary Label")
        if frame[["InteractorA", "InteractorB"]].isna().any().any():
            raise ValueError(f"{name} has missing protein identifiers")
        keys = frame.apply(_pair_key, axis=1)
        if keys.duplicated().any():
            raise ValueError(f"{name} contains duplicate unordered protein pairs")
        rank = keys.map(lambda key: hashlib.sha256(f"{seed}\0{name}\0{key}".encode()).hexdigest())
        parts = []
        for label in (0, 1):
            group = frame.loc[frame.Label.eq(label)].copy()
            group["_rank"] = rank.loc[group.index]
            take = min(len(group), max(1, math.ceil(len(group) * fraction))) if len(group) else 0
            parts.append(group.sort_values("_rank").head(take))
        result = pd.concat(parts, ignore_index=True).sort_values("_rank").drop(columns="_rank").reset_index(drop=True)
        sampled[name] = result
        report[name] = {
            "source_rows": len(frame),
            "sample_rows": len(result),
            "source_labels": {str(k): int(v) for k, v in frame.Label.value_counts().sort_index().items()},
            "sample_labels": {str(k): int(v) for k, v in result.Label.value_counts().sort_index().items()},
            "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        }
    pair_sets = {name: set(frame.apply(_pair_key, axis=1)) for name, frame in sampled.items()}
    names = list(pair_sets)
    overlap = {f"{a}:{b}": len(pair_sets[a] & pair_sets[b]) for i, a in enumerate(names) for b in names[i+1:]}
    if any(overlap.values()):
        raise ValueError(f"sampled split pair overlap: {overlap}")
    return sampled, {"fraction": fraction, "seed": seed, "splits": report, "pair_overlap": overlap}


def write_sample(directory=SAMPLE_DIR, *, fraction=0.1, seed=42, sources=SOURCE_SPLITS):
    sampled, report = sample_splits(sources, fraction=fraction, seed=seed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in sampled.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_quick_sample(directory=QUICK_DIR, *, max_pairs_per_split=64, seed=42):
    """Make a common smoke-test cohort with local structures and sequence cache."""
    if max_pairs_per_split < 2:
        raise ValueError("max_pairs_per_split must be at least two")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report = {"parent": str(COMMON_DIR), "seed": seed, "max_pairs_per_split": max_pairs_per_split,
              "selection": "hash-ranked within label from common cached cohort",
              "splits": {}}
    for name in SOURCE_SPLITS:
        frame = pd.read_csv(COMMON_DIR / f"{name}.csv")
        keys = frame.apply(_pair_key, axis=1)
        ranks = keys.map(lambda key: hashlib.sha256(f"{seed}\0{name}\0{key}".encode()).hexdigest())
        parts = []
        for label in (0, 1):
            group = frame.loc[frame.Label.eq(label)].copy()
            group["_rank"] = ranks.loc[group.index]
            parts.append(group.sort_values("_rank").head(max_pairs_per_split // 2))
        result = pd.concat(parts, ignore_index=True).sort_values("_rank").drop(columns="_rank")
        result.to_csv(directory / f"{name}.csv", index=False)
        report["splits"][name] = {"parent_rows": len(frame), "rows": len(result), "labels": {str(k): int(v) for k, v in result.Label.value_counts().sort_index().items()}}
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_common_cached_sample(directory=COMMON_DIR):
    """Use identical locally available inputs for every architecture comparison."""
    from gmn.fingerprint_cache import ShardedCache
    from gmn.paths import ALPHAFOLD_DIR, EMB_PER_PROTEIN_DIR, FINGERPRINT_CACHE_DIR

    full_sequence_ids = set(ShardedCache(FINGERPRINT_CACHE_DIR / "sequence"))
    protein_embedding_ids = {p.stem for p in EMB_PER_PROTEIN_DIR.glob("*.pt")}
    structure_ids = {p.stem for p in ALPHAFOLD_DIR.glob("*.pdb") if p.stat().st_size > 0}
    common_ids = full_sequence_ids & protein_embedding_ids & structure_ids
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report = {"parent": str(SAMPLE_DIR), "selection": "both local PDB and both cached embedding modes", "splits": {}}
    for name in SOURCE_SPLITS:
        frame = pd.read_csv(SAMPLE_DIR / f"{name}.csv")
        result = frame.loc[frame.InteractorA.isin(common_ids) & frame.InteractorB.isin(common_ids)].reset_index(drop=True)
        result.to_csv(directory / f"{name}.csv", index=False)
        report["splits"][name] = {"parent_rows": len(frame), "rows": len(result),
                                   "labels": {str(k): int(v) for k, v in result.Label.value_counts().sort_index().items()}}
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

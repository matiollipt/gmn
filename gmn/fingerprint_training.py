"""Audited two-stage training, validation selection, evaluation and run exports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.nn import functional as F

from gmn.fingerprint import (
    FingerprintConfig,
    FusionPredictor,
    StructuralPredictor,
    digest_json,
    encoder_hash,
    tensor_hash,
    validate_graph,
)
from gmn.fingerprint_cache import ShardedCache, validate_embedding
from gmn.progress import progress
from gmn.paths import (
    ALPHAFOLD_DIR,
    FINGERPRINT_CACHE_DIR,
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
)
from gmn.variational_ppi import protein_graph_from_pdb


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 8
    epochs: int = 30
    patience: int = 5
    structural_lr: float = 1e-3
    fusion_lr: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 42
    selection_metric: str = "average_precision"

    def __post_init__(self):
        if min(self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("batch size, epochs and patience must be positive")
        if not all(
            np.isfinite(v) and v > 0 for v in (self.structural_lr, self.fusion_lr)
        ):
            raise ValueError("learning rates must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight decay must be finite and nonnegative")
        if self.selection_metric not in {"average_precision", "roc_auc"}:
            raise ValueError("selection_metric must be average_precision or roc_auc")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_splits(paths=None):
    paths = paths or {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}
    return {
        name: pd.read_csv(path)
        for name, path in progress(
            paths.items(),
            desc="Load PPI splits",
            unit="split",
            item_label=lambda item: item[0],
        )
    }


def audit_splits(splits, *, strict=True):
    """Report protein overlap; reject duplicate unordered pairs and sequence conflicts.

    Shared proteins are recorded rather than automatically removed: this preserves
    supplied splits. A protein-disjoint claim is valid only if overlap counts are zero.
    """
    seen, sequences, proteins, report, errors = {}, {}, {}, {}, []
    for name, frame in progress(
        splits.items(),
        desc="Audit PPI splits",
        unit="split",
        item_label=lambda item: item[0],
    ):
        if not {"InteractorA", "InteractorB", "Label"} <= set(frame):
            raise ValueError("expected InteractorA, InteractorB, Label")
        if (
            not frame.Label.isin([0, 1]).all()
            or frame[["InteractorA", "InteractorB"]].isna().any().any()
        ):
            raise ValueError("invalid labels or protein identities")
        duplicates = conflicts = self_pairs = sequence_conflicts = 0
        ids, keys = set(), set()
        for row in frame.to_dict("records"):
            a, b, label = row["InteractorA"], row["InteractorB"], int(row["Label"])
            if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
                raise ValueError("protein identities must be nonempty strings")
            key = tuple(sorted((a, b)))
            duplicates += int(key in seen)
            conflicts += int(key in seen and seen[key][1] != label)
            self_pairs += int(a == b)
            seen[key] = (name, label)
            keys.add(key)
            ids.update((a, b))
            for side in ("A", "B"):
                pid, sequence = row[f"Interactor{side}"], row.get(f"Sequence{side}")
                if sequence is not None:
                    if not isinstance(sequence, str) or not sequence:
                        errors.append(f"{name}: missing sequence for {pid}")
                    elif pid in sequences and sequences[pid] != sequence:
                        sequence_conflicts += 1
                    else:
                        sequences[pid] = sequence
        report[name] = dict(
            pairs=len(frame),
            unique_pairs=len(keys),
            proteins=len(ids),
            duplicate_pairs=duplicates,
            conflicting_labels=conflicts,
            self_pairs=self_pairs,
            sequence_conflicts=sequence_conflicts,
        )
        if duplicates or conflicts or self_pairs or sequence_conflicts:
            errors.append(
                f"{name}: duplicates/conflicts/self-pairs/sequence inconsistencies"
            )
        proteins[name] = ids
    names = list(splits)
    overlap = {
        f"{a}:{b}": len(proteins[a] & proteins[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    report = dict(splits=report, protein_overlap=overlap, errors=errors)
    if strict and errors:
        raise ValueError("split integrity failed: " + "; ".join(errors))
    return report, sequences


def split_manifest(splits):
    return {
        name: dict(
            sha256=digest_json(frame.to_dict("records")), rows=frame.to_dict("records")
        )
        for name, frame in splits.items()
    }


class LocalGraphs(Mapping):
    """One validated graph per source/configuration, with bounded lazy disk reuse."""

    def __init__(self, sequences, config, directory=ALPHAFOLD_DIR, *, cache_dir=None):
        self.sequences, self.config, self.directory = sequences, config, Path(directory)
        self.graph_options = dict(
            positional_dim=config.positional_dim, radius=config.graph_radius
        )
        path = (
            cache_dir
            if cache_dir is not None
            else FINGERPRINT_CACHE_DIR / "graphs" / digest_json(self.graph_options)
        )
        self.cache = ShardedCache(path)

    def __iter__(self):
        return iter(self.sequences)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, pid):
        from gmn.baseline import digest
        from torch_geometric.data import Data

        sequence = self.sequences[pid]
        path = self.directory / f"{pid}.pdb"
        expected = dict(
            schema_version=1,
            validation_policy="exact-sequence-single-chain-v1",
            protein_id=pid,
            sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
            structure_sha256=digest(path),
            graph_options=self.graph_options,
        )
        try:
            graph = Data(**self.cache.get_valid(pid, expected)["graph"])
            validate_graph(graph, self.config)
            return graph
        except (KeyError, ValueError, OSError, RuntimeError, EOFError):
            graph = protein_graph_from_pdb(pid, sequence, path, **self.graph_options)
            validate_graph(graph, self.config)
            self.cache.put_many(
                [(pid, dict(provenance=expected, graph=graph.to_dict()))]
            )
            return graph


def eligible_cohort(splits, graphs, embeddings=None, config=None):
    """Validate each source once; export all exclusion reasons and pair attrition."""
    audit, _ = audit_splits(splits)
    ids = sorted(
        set().union(*(set(f.InteractorA) | set(f.InteractorB) for f in splits.values()))
    )
    rows, eligible = [], set()
    for pid in progress(
        ids, desc="Validate protein eligibility", unit="protein", item_label=str
    ):
        reason = ""
        source = {}
        try:
            graph = graphs[pid]
            if config is not None:
                validate_graph(graph, config)
            source = dict(
                sequence_sha256=hashlib.sha256(graph.sequence.encode()).hexdigest(),
                structure_sha256=getattr(
                    graph, "structure_sha256", tensor_hash(graph.pos)
                ),
                graph_sha256=digest_json(
                    {
                        key: tensor_hash(graph[key])
                        for key in ("x", "pos", "seq_pos", "edge_index", "edge_attr")
                    }
                ),
            )
        except (KeyError, FileNotFoundError, ValueError, OSError) as error:
            reason = f"structure: {error}"
        if not reason and embeddings is not None:
            try:
                validate_embedding(embeddings[pid], graph.sequence, config)
            except (KeyError, FileNotFoundError, ValueError, OSError) as error:
                reason = f"embedding: {error}"
        if not reason:
            eligible.add(pid)
        rows.append(dict(protein_id=pid, eligible=not reason, reason=reason, **source))
    filtered, attrition = {}, []
    for name, frame in progress(
        splits.items(),
        desc="Audit PPI splits",
        unit="split",
        item_label=lambda item: item[0],
    ):
        keep = frame.InteractorA.isin(eligible) & frame.InteractorB.isin(eligible)
        filtered[name] = frame.loc[keep].reset_index(drop=True)
        for label in (0, 1):
            total = int((frame.Label == label).sum())
            retained = int((filtered[name].Label == label).sum())
            attrition.append(
                dict(
                    split=name,
                    label=label,
                    original=total,
                    retained=retained,
                    excluded=total - retained,
                )
            )
    return filtered, dict(integrity=audit, proteins=rows, attrition=attrition)


class CachedPairs:
    """Pair batching with sorted unique proteins; works with a lazy cache or graphs."""

    def __init__(self, frame, source, batch_size=8):
        self.frame, self.source, self.batch_size = (
            frame.reset_index(drop=True),
            source,
            batch_size,
        )

    def batches(self, *, seed=None):
        order = np.arange(len(self.frame))
        if seed is not None:
            np.random.default_rng(seed).shuffle(order)
        for start in range(0, len(order), self.batch_size):
            rows = self.frame.iloc[order[start : start + self.batch_size]]
            ids = sorted(set(rows.InteractorA) | set(rows.InteractorB))
            lookup = {pid: i for i, pid in enumerate(ids)}
            yield (
                [self.source[pid] for pid in ids],
                torch.tensor([lookup[p] for p in rows.InteractorA]),
                torch.tensor([lookup[p] for p in rows.InteractorB]),
                torch.tensor(rows.Label.to_numpy(), dtype=torch.float32),
                ids,
            )


def _to_device(values, device, structural):
    return [g.clone().to(device) for g in values] if structural else values


@torch.no_grad()
def evaluate(model, frame, source, *, batch_size=8, description="Evaluate pairs"):
    model.eval()
    device = next(model.parameters()).device
    logits = []
    for records, a, b, _, _ in progress(
        CachedPairs(frame, source, batch_size).batches(),
        desc=description,
        total=(len(frame) + batch_size - 1) // batch_size,
    ):
        records = _to_device(records, device, isinstance(model, StructuralPredictor))
        logits.append(model(records, a.to(device), b.to(device)).cpu())
    if not logits:
        raise ValueError("cannot evaluate an empty cohort")
    probabilities = torch.cat(logits).sigmoid().numpy()
    table = frame.copy()
    table["probability"] = probabilities
    return table


def select_threshold(labels, probabilities):
    if len(set(labels)) != 2:
        raise ValueError("validation requires both labels for threshold selection")
    # O(n log n), including the all-negative operating point. Ties use the
    # highest threshold among equal balanced accuracies, deterministically.
    order = np.argsort(-np.asarray(probabilities), kind="stable")
    y, p = np.asarray(labels)[order], np.asarray(probabilities)[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tpr = np.cumsum(y)[last] / y.sum()
    fpr = np.cumsum(1 - y)[last] / (1 - y).sum()
    scores = np.r_[0.5, (tpr + 1 - fpr) / 2]
    thresholds = np.r_[np.nextafter(p[0], np.inf), p[last]]
    return float(thresholds[np.argmax(scores)])


def metrics(table, threshold=0.5):
    y, p = table.Label.to_numpy(), table.probability.to_numpy()
    hard = p >= threshold
    both = len(set(y)) == 2
    return dict(
        average_precision=float(average_precision_score(y, p)) if both else None,
        roc_auc=float(roc_auc_score(y, p)) if both else None,
        balanced_accuracy=float(balanced_accuracy_score(y, hard)) if both else None,
        precision=float(precision_score(y, hard, zero_division=0)),
        recall=float(recall_score(y, hard, zero_division=0)),
        brier=float(brier_score_loss(y, p)),
        threshold=float(threshold),
        pairs=len(y),
    )


def fit(model, splits, source, training=TrainingConfig(), *, upstream=None):
    """Only train rows reach an optimizer; configured validation metric selects epoch.

    The caller seeds BEFORE constructing the model. Seeds here control shuffling
    and dropout too. Test data are neither evaluated nor used for selection here.
    """
    audit, _ = audit_splits(splits)
    for split in ("train", "val"):
        if splits[split].empty or splits[split].Label.nunique() != 2:
            raise ValueError(f"{split} needs nonempty examples from both classes")
    seed_everything(training.seed)
    structural = isinstance(model, StructuralPredictor)
    if not structural:
        ids = set().union(
            *(
                set(f.InteractorA) | set(f.InteractorB)
                for name, f in splits.items()
                if name in {"train", "val"}
            )
        )
        first = source[sorted(ids)[0]]["provenance"]
        expected_encoder = (upstream or {}).get(
            "encoder_sha256", first["encoder_sha256"]
        )
        validate_fusion_source(source, model.config, expected_encoder, ids)
        upstream = {
            "encoder_sha256": expected_encoder,
            "embedding_id": first["embedding_id"],
            "cache_id": getattr(source, "identifier", None),
            **(upstream or {}),
        }
        model.expected_encoder_id = expected_encoder
        model.expected_embedding_id = first["embedding_id"]
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.structural_lr if structural else training.fusion_lr,
        weight_decay=training.weight_decay,
    )
    best_score, best, wait, history, selected_epoch = -1.0, None, 0, [], 0
    started = time.perf_counter()
    for epoch in range(1, training.epochs + 1):
        model.train()
        loss_sum, examples = 0.0, 0
        running = {}
        stage = "Structure" if structural else "Fusion"
        for records, a, b, labels, _ in progress(
            CachedPairs(splits["train"], source, training.batch_size).batches(
                seed=training.seed + epoch
            ),
            desc=f"{stage} | train | epoch {epoch}/{training.epochs}",
            total=(len(splits["train"]) + training.batch_size - 1)
            // training.batch_size,
            metrics=running,
        ):
            records = _to_device(records, device, structural)
            optimizer.zero_grad(set_to_none=True)
            logits = model(records, a.to(device), b.to(device))
            loss = F.binary_cross_entropy_with_logits(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            examples += len(labels)
            running.update(BCE=f"{loss_sum/examples:.4f}", pairs=examples)
        val = evaluate(
            model,
            splits["val"],
            source,
            batch_size=training.batch_size,
            description=f"{stage} | validation | epoch {epoch}/{training.epochs}",
        )
        val_metrics = metrics(val)
        score = val_metrics[training.selection_metric]
        history.append(
            dict(epoch=epoch, train_bce=loss_sum / examples,
                 val_average_precision=val_metrics["average_precision"],
                 val_roc_auc=val_metrics["roc_auc"])
        )
        if score > best_score:
            best_score, selected_epoch, wait = score, epoch, 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= training.patience:
            break
    model.load_state_dict(best)
    model.eval()
    val = evaluate(
        model,
        splits["val"],
        source,
        batch_size=training.batch_size,
        description=f"{stage} | selected checkpoint validation",
    )
    threshold = select_threshold(val.Label, val.probability)
    checkpoint = dict(
        schema_version=1,
        family="structural" if structural else "fusion",
        config=asdict(model.config),
        training=asdict(training),
        state_dict=best,
        selected_epoch=selected_epoch,
        history=history,
        threshold=threshold,
        validation_metrics=metrics(val, threshold),
        split_manifest=split_manifest(splits),
        integrity=audit,
        upstream=upstream or {},
        runtime_seconds=time.perf_counter() - started,
        optimizer_split="train",
        torch_version=str(torch.__version__),
    )
    if structural:
        checkpoint["encoder_sha256"] = encoder_hash(model.encoder)
    return checkpoint


def save_run(directory, model, checkpoint, splits, source):
    """Evaluate test once after selection, export pair IDs, reliability and history."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table = evaluate(
        model,
        splits["test"],
        source,
        batch_size=checkpoint["training"]["batch_size"],
        description=f"{checkpoint['family'].title()} | held-out testing",
    )
    checkpoint["test_metrics"] = metrics(table, checkpoint["threshold"])
    table["prediction"] = (table.probability >= checkpoint["threshold"]).astype(int)
    table.to_csv(directory / "test_predictions.csv", index=False)
    torch.save(checkpoint, directory / "checkpoint.pt")
    metadata = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    (directory / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False)
    )
    pd.DataFrame(checkpoint["history"]).to_csv(
        directory / "learning_curves.csv", index=False
    )
    import matplotlib.pyplot as plt

    bins = np.minimum((table.probability.to_numpy() * 10).astype(int), 9)
    reliability = (
        table.assign(bin=bins)
        .groupby("bin")
        .agg(
            mean_probability=("probability", "mean"),
            positive_fraction=("Label", "mean"),
            count=("Label", "size"),
        )
    )
    reliability.to_csv(directory / "reliability.csv")
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect reliability")
    ax.plot(
        reliability.mean_probability,
        reliability.positive_fraction,
        "o-",
        label="Test bins",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted probability",
        ylabel="Fraction of positive labels",
        title="Test reliability (10 fixed bins)",
    )
    ax.legend()
    fig.savefig(directory / "reliability.png", dpi=140)
    plt.close(fig)
    return table


def load_checkpoint(path, *, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("family") not in {
        "structural",
        "fusion",
    }:
        raise ValueError(
            "not a deterministic fingerprint checkpoint; use the baseline reader"
        )
    config = FingerprintConfig(**checkpoint["config"])
    model = (
        StructuralPredictor(config)
        if checkpoint["family"] == "structural"
        else FusionPredictor(config)
    )
    model.load_state_dict(checkpoint["state_dict"])
    if checkpoint["family"] == "structural" and checkpoint.get(
        "encoder_sha256"
    ) != encoder_hash(model.encoder):
        raise ValueError(
            "structural checkpoint encoder hash does not match its weights"
        )
    if checkpoint["family"] == "fusion":
        model.expected_encoder_id = checkpoint["upstream"].get("encoder_sha256")
        model.expected_embedding_id = checkpoint["upstream"].get("embedding_id")
    return model.to(device).eval(), checkpoint


def validate_fusion_source(cache, config, encoder_id, ids):
    """Refuse mixed encoders/configurations even when individual records are valid."""
    embedding_id = None
    for pid in progress(
        sorted(ids), desc="Validate fusion cache", unit="protein", item_label=str
    ):
        p = cache[pid]["provenance"]
        if p["encoder_sha256"] != encoder_id:
            raise ValueError(f"different upstream encoder for {pid}")
        if embedding_id is not None and p["embedding_id"] != embedding_id:
            raise ValueError(f"different sequence encoder for {pid}")
        embedding_id = p["embedding_id"]
        expected = config.upstream()
        actual = p["upstream"]
        if not set(expected["radii"]) <= set(actual["radii"]) or any(
            digest_json(expected[k]) != digest_json(actual[k])
            for k in expected
            if k != "radii"
        ):
            raise ValueError(f"incompatible upstream configuration for {pid}")


def ablations(config):
    return {
        "structure_only": replace(config, modalities=("structure",)),
        "sequence_only": replace(config, modalities=("sequence",)),
        "without_context": replace(config, modalities=("structure", "sequence")),
        "equal_weights": replace(config, equal_weights=True),
        "learned": config,
        **{f"radius_{r:g}": replace(config, radii=(r,)) for r in config.radii},
    }


def compare_variants(
    splits,
    cache,
    config,
    training,
    output,
    *,
    encoder_id,
    seeds=(42, 43, 44),
    variants=None,
):
    """Matched cohort/budgets; seeds are declared in advance, never selected by test.

    Use a single upstream encoder as a controlled comparison of fusion variants.
    To measure full two-stage seed variability use benchmark_two_stage below.
    """
    rows = []
    ids = set().union(
        *(set(f.InteractorA) | set(f.InteractorB) for f in splits.values())
    )
    validate_fusion_source(cache, config, encoder_id, ids)
    for name, variant in progress(
        (variants or ablations(config)).items(),
        desc="Compare fusion variants",
        unit="variant",
        item_label=lambda item: item[0],
    ):
        for seed in progress(
            seeds, desc="Compare declared seeds", unit="seed", item_label=str
        ):
            seed_everything(seed)
            model = FusionPredictor(variant)
            run = fit(
                model,
                splits,
                cache,
                replace(training, seed=seed),
                upstream=dict(encoder_sha256=encoder_id, cache_id=cache.identifier),
            )
            save_run(Path(output) / name / str(seed), model, run, splits, cache)
            rows.append(dict(variant=name, seed=seed, **run["test_metrics"]))
    table = pd.DataFrame(rows)
    table.to_csv(Path(output) / "comparison.csv", index=False)
    table.groupby("variant").agg(
        {
            k: ["mean", "std"]
            for k in (
                "average_precision",
                "roc_auc",
                "balanced_accuracy",
                "precision",
                "recall",
                "brier",
            )
        }
    ).to_csv(Path(output) / "variability.csv")
    return table


def benchmark_two_stage(
    splits,
    graphs,
    sequence_cache,
    config,
    training,
    output,
    *,
    seeds=(42, 43, 44),
    variants=None,
):
    from gmn.fingerprint_cache import build_cache

    output = Path(output)
    tables = []
    for seed in progress(
        seeds, desc="Compare declared seeds", unit="seed", item_label=str
    ):
        seed_everything(seed)
        structural = StructuralPredictor(config)
        run = fit(structural, splits, graphs, replace(training, seed=seed))
        directory = output / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(run, directory / "structural.pt")
        cache, _ = build_cache(
            graphs, sequence_cache, structural.encoder, config, directory / "cache"
        )
        tables.append(
            compare_variants(
                splits,
                cache,
                config,
                training,
                directory / "fusion",
                encoder_id=run["encoder_sha256"],
                seeds=(seed,),
                variants=variants,
            )
        )
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / "comparison.csv", index=False)
    result.groupby("variant").agg(
        {
            k: ["mean", "std"]
            for k in (
                "average_precision",
                "roc_auc",
                "balanced_accuracy",
                "precision",
                "recall",
                "brier",
            )
        }
    ).to_csv(output / "variability.csv")
    return result

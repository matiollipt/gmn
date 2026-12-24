# ==============================================================================
# train_variational_ppi.py
# ==============================================================================

"""CLI entrypoint for training and benchmarking Variational PPI GNN backbones."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from gmn.progress import progress
from gmn.embedding_batches import resolve_embedding_device
from gmn.datasets import collate_graphlet_pairs
from gmn.logger_setup import get_logger
from gmn.paths import (
    ALPHAFOLD_DIR,
    EMB_PER_PROTEIN_DIR,
    EMB_PER_RESIDUE_DIR,
    MODELS_DIR,
    TEST_FILE,
    TRAIN_FILE,
    VAL_FILE,
)
from gmn.protein_embedding import EmbeddingMode, load_or_compute_embeddings
from gmn.variational_ppi import (
    BackboneType,
    ProteinPairDataset,
    VariationalPPIPredictor,
    compose_residue_features,
    joint_loss,
    protein_graph_from_pdb,
)

ALL_BACKBONES: Tuple[BackboneType, ...] = ("gcn", "sage", "gat", "gin")
log = get_logger()
console = Console()


def resolve_device(device_arg: str) -> torch.device:
    """Use CUDA when available and report an automatic CPU fallback."""
    return resolve_embedding_device(device_arg)


def select_balanced_pairs(df: pd.DataFrame, max_pairs: int, seed: int) -> pd.DataFrame:
    """Select up to *max_pairs* balanced across positive and negative labels."""
    if max_pairs <= 0 or len(df) <= max_pairs:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    pos = df[df.Label == 1]
    neg = df[df.Label == 0]
    half = max_pairs // 2
    n_pos = min(len(pos), half)
    n_neg = min(len(neg), max_pairs - n_pos)
    pos_idx = rng.choice(len(pos), size=n_pos, replace=False) if n_pos > 0 else []
    neg_idx = rng.choice(len(neg), size=n_neg, replace=False) if n_neg > 0 else []
    sampled = pd.concat([pos.iloc[pos_idx], neg.iloc[neg_idx]], ignore_index=True)
    perm = rng.permutation(len(sampled))
    return sampled.iloc[perm].reset_index(drop=True)


def prepare_splits_and_graphs(
    splits: Dict[str, Path],
    structure_dir: Path,
    max_pairs: int = 0,
    seed: int = 42,
    positional_dim: int = 16,
    spatial_mode: str = "radius",
    radius: float = 8.0,
    k: int = 16,
    embedding_mode: EmbeddingMode = "per_protein",
    per_protein_dir: Path = EMB_PER_PROTEIN_DIR,
    per_residue_dir: Path = EMB_PER_RESIDUE_DIR,
    compute_missing_embeddings: bool = True,
    allow_download: bool = False,
    embedding_device: str = "auto",
    embedding_batch_size: int = 8,
    max_embedding_batch_tokens: int = 4096,
    residue_embedding_source=None,
    separate_residue_streams: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Data]]:
    """Filter splits to pairs with valid local AlphaFold structures and build graphs with optional ProtBERT features."""
    if embedding_mode not in {"none", "per_protein", "per_residue"}:
        raise ValueError(f"Unsupported embedding_mode: {embedding_mode}")

    structure_dir = Path(structure_dir)
    cached_ids = {p.stem for p in structure_dir.glob("*.pdb") if p.stat().st_size > 0}
    if not cached_ids:
        raise FileNotFoundError(
            f"No .pdb files found in '{structure_dir}'. Consolidate or download AlphaFold structures first."
        )

    candidate_splits: Dict[str, pd.DataFrame] = {}
    needed_sequences: Dict[str, str] = {}

    for split_name, csv_path in progress(splits.items(), desc="Load legacy PPI splits",
                                         unit="split", item_label=lambda item: item[0]):
        df = pd.read_csv(csv_path)
        mask = (
            df.InteractorA.isin(cached_ids)
            & df.InteractorB.isin(cached_ids)
            & df.SequenceA.str.len().between(1, 1500)
            & df.SequenceB.str.len().between(1, 1500)
        )
        filtered = df[mask].reset_index(drop=True)
        pre_cap = int(max_pairs * 1.25) if max_pairs > 0 else 0
        sampled = select_balanced_pairs(filtered, pre_cap, seed)
        candidate_splits[split_name] = sampled
        for row in sampled.itertuples(index=False):
            needed_sequences.setdefault(row.InteractorA, row.SequenceA)
            needed_sequences.setdefault(row.InteractorB, row.SequenceB)

    # First pass: validate structures and build base topology
    raw_graphs: Dict[str, Data] = {}
    excluded = 0
    for pid in progress(sorted(needed_sequences), desc="Build validated protein graphs", unit="protein", item_label=str):
        seq = needed_sequences[pid]
        pdb_path = structure_dir / f"{pid}.pdb"
        try:
            raw_graphs[pid] = protein_graph_from_pdb(
                pid,
                seq,
                pdb_path,
                positional_dim=positional_dim,
                spatial_mode=spatial_mode,  # type: ignore[arg-type]
                radius=radius,
                k=k,
            )
        except ValueError:
            excluded += 1

    valid_ids = set(raw_graphs)
    final_splits: Dict[str, pd.DataFrame] = {}
    used_ids: set[str] = set()
    for split_name, df in candidate_splits.items():
        valid_df = df[df.InteractorA.isin(valid_ids) & df.InteractorB.isin(valid_ids)].reset_index(drop=True)
        valid_df = select_balanced_pairs(valid_df, max_pairs, seed)
        if len(valid_df) == 0:
            raise RuntimeError(f"No valid structural pairs available for split '{split_name}'.")
        final_splits[split_name] = valid_df
        used_ids.update(valid_df.InteractorA)
        used_ids.update(valid_df.InteractorB)

    active_sequences = {pid: needed_sequences[pid] for pid in sorted(used_ids)}
    embeddings: Dict[str, torch.Tensor] = {}
    if embedding_mode == "per_residue" and residue_embedding_source is not None:
        from gmn.fingerprint_cache import validate_embedding

        for pid in progress(sorted(active_sequences), desc="Load cached residue embeddings",
                            unit="protein", item_label=str):
            record = residue_embedding_source[pid]
            validate_embedding(record, active_sequences[pid])
            embeddings[pid] = record["residues"].float()
    elif embedding_mode in {"per_protein", "per_residue"}:
        embeddings = load_or_compute_embeddings(
            active_sequences,
            mode=embedding_mode,  # type: ignore[arg-type]
            per_protein_dir=per_protein_dir,
            per_residue_dir=per_residue_dir,
            compute_missing=compute_missing_embeddings,
            allow_download=allow_download, device=embedding_device,
            batch_size=embedding_batch_size, max_batch_tokens=max_embedding_batch_tokens,
        )

    graphs: Dict[str, Data] = {}
    for pid in progress(sorted(used_ids), desc="Attach sequence features", unit="protein", item_label=str):
        base_g = raw_graphs[pid]
        if embedding_mode == "per_protein":
            emb = embeddings[pid].reshape(1, -1).to(dtype=torch.float32)
            base_g.protein_embedding = emb
            graphs[pid] = base_g
        elif embedding_mode == "per_residue":
            res_feat = compose_residue_features(base_g.sequence, embeddings[pid], include_onehot=True)
            base_g.residue_features = res_feat
            base_g.x = torch.cat((res_feat[:, :20] if separate_residue_streams else res_feat,
                                  base_g.seq_pe), dim=1)
            graphs[pid] = base_g
        else:
            graphs[pid] = base_g

    log.info(
        f"Prepared {len(graphs)} validated protein graphs (embedding_mode={embedding_mode}, excluded={excluded}) "
        f"across train={len(final_splits['train'])}, val={len(final_splits['val'])}, test={len(final_splits['test'])} pairs."
    )
    return final_splits, graphs


def infer_feature_dims(graphs: Dict[str, Data]) -> Tuple[int, int]:
    """Return ``(residue_dim, protein_embedding_dim)`` from a non-empty graph mapping."""
    sample = next(iter(graphs.values()))
    residue_dim = int(sample.residue_features.shape[1])
    protein_embedding_dim = (
        int(sample.protein_embedding.shape[1]) if "protein_embedding" in sample else 0
    )
    return residue_dim, protein_embedding_dim


def train_one_epoch(
    model: VariationalPPIPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
    recon_weight: float,
    max_grad_norm: float | None = None,
) -> Dict[str, float]:
    model.train()
    totals = {"total": 0.0, "bce": 0.0, "kl": 0.0, "feature": 0.0, "contact": 0.0, "reconstruction": 0.0}
    total_pairs = 0
    running = {}
    for g1, g2, y in progress(loader, desc="Train variational PPI", metrics=running):
        g1, g2, y = g1.to(device), g2.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(g1, g2)
        losses = joint_loss(out, y, beta=beta, recon_weight=recon_weight)
        losses["total"].backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        bs = y.size(0)
        total_pairs += bs
        for k in totals:
            totals[k] += float(losses[k].item()) * bs
        running.update(loss=f"{totals['total']/total_pairs:.4f}", pairs=total_pairs)
    return {k: v / max(total_pairs, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_split(
    model: VariationalPPIPredictor,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    recon_weight: float,
    mc_samples: int = 16,
    seed: int = 42,
    description: str = "Validation / testing",
) -> Dict[str, float]:
    model.eval()
    totals = {"total": 0.0, "bce": 0.0, "kl": 0.0, "feature": 0.0, "contact": 0.0, "reconstruction": 0.0}
    total_pairs = 0
    probs_list: List[torch.Tensor] = []
    std_list: List[torch.Tensor] = []
    sigma_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []

    gen = torch.Generator(device=device).manual_seed(seed)
    running = {}
    for g1, g2, y in progress(loader, desc=description, metrics=running):
        g1, g2, y = g1.to(device), g2.to(device), y.to(device)
        out = model(g1, g2, sample=False)
        losses = joint_loss(out, y, beta=beta, recon_weight=recon_weight)
        bs = y.size(0)
        total_pairs += bs
        for k in totals:
            totals[k] += float(losses[k].item()) * bs

        unc = model.predict_uncertainty(g1, g2, mc_samples=mc_samples, generator=gen)
        probs_list.append(unc["probability_mean"].cpu())
        std_list.append(unc["probability_std"].cpu())
        sigma_mean = 0.5 * (unc["sigma_a"].mean(dim=-1) + unc["sigma_b"].mean(dim=-1))
        sigma_list.append(sigma_mean.cpu())
        targets_list.append(y.cpu())
        running.update(loss=f"{totals['total']/total_pairs:.4f}", pairs=total_pairs, MC=mc_samples)

    probs = torch.cat(probs_list).numpy()
    stds = torch.cat(std_list).numpy()
    sigmas = torch.cat(sigma_list).numpy()
    targets = torch.cat(targets_list).numpy()
    preds = (probs >= 0.5).astype(np.float32)

    acc = float(balanced_accuracy_score(targets, preds))
    auc = float(roc_auc_score(targets, probs)) if len(np.unique(targets)) > 1 else 0.5

    metrics = {k: v / max(total_pairs, 1) for k, v in totals.items()}
    metrics.update(
        balanced_accuracy=acc,
        roc_auc=auc,
        probability_std_mean=float(stds.mean()),
        latent_sigma_mean=float(sigmas.mean()),
    )
    return metrics


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark Variational PPI GNN architectures (gcn, sage, gat, gin)."
    )
    parser.add_argument(
        "--backbone",
        choices=[*ALL_BACKBONES, "all"],
        default="all",
        help="GNN backbone architecture to train, or 'all' to benchmark all four.",
    )
    parser.add_argument(
        "--embedding-mode",
        choices=["per_protein", "per_residue", "none"],
        default="per_protein",
        help="ProtBERT sequence embedding mode ('per_protein' by default, 'per_residue', or 'none').",
    )
    parser.add_argument("--feature-fusion", choices=("concat", "gated_residue"), default="concat",
                        help="Choose direct concatenation or separate learned residue projections with a gate.")
    parser.add_argument("--reuse-full-sequence-cache", action="store_true",
                        help="Use validated per-residue ProtBERT vectors already in the fingerprint cache.")
    parser.add_argument("--spatial-mode", choices=["radius", "knn"], default="radius")
    parser.add_argument("--radius", type=float, default=8.0, help="C-alpha contact cutoff in Angstroms.")
    parser.add_argument("--k", type=int, default=16, help="Number of nearest neighbors when spatial-mode=knn.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs per backbone.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size of protein pairs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="GNN hidden channel dimension.")
    parser.add_argument("--latent-dim", type=int, default=32, help="Variational bottleneck dimension.")
    parser.add_argument("--positional-dim", type=int, default=16, help="Sinusoidal positional encoding dimension.")
    parser.add_argument("--dropout", type=float, default=0.2, help="GNN dropout probability.")
    parser.add_argument("--normalize-pooled", action=argparse.BooleanOptionalAction, default=True,
                        help="Normalize pooled graph features before Gaussian latent heads (default: enabled for new runs).")
    parser.add_argument("--max-grad-norm", type=float, default=1.0,
                        help="Gradient norm clipping for stable training (default: 1.0).")
    parser.add_argument("--beta", type=float, default=0.001, help="KL divergence weight.")
    parser.add_argument("--recon-weight", type=float, default=1.0, help="Node + contact reconstruction weight.")
    parser.add_argument("--mc-samples", type=int, default=16, help="Monte Carlo draws for uncertainty evaluation.")
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=400,
        help="Max balanced pairs per split (set to 0 to use all available pairs).",
    )
    parser.add_argument("--structure-dir", type=Path, default=ALPHAFOLD_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--allow-download", action="store_true",
                        help="permit missing ProtBERT weights to be downloaded")
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--max-embedding-batch-tokens", type=int, default=4096)
    return parser.parse_args(argv)


def main(argv=None) -> List[Dict[str, object]]:
    args = parse_args(argv)
    if args.feature_fusion == "gated_residue" and args.embedding_mode != "per_residue":
        raise ValueError("gated_residue requires --embedding-mode per_residue")
    if args.reuse_full_sequence_cache and args.embedding_mode != "per_residue":
        raise ValueError("--reuse-full-sequence-cache requires --embedding-mode per_residue")
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    backbones: Tuple[BackboneType, ...] = (
        ALL_BACKBONES if args.backbone == "all" else (args.backbone,)  # type: ignore[assignment]
    )

    splits = {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}
    residue_source = None
    if args.reuse_full_sequence_cache:
        from gmn.fingerprint_cache import ShardedCache
        from gmn.paths import FINGERPRINT_CACHE_DIR
        residue_source = ShardedCache(FINGERPRINT_CACHE_DIR / "sequence")
    split_dfs, graphs = prepare_splits_and_graphs(
        splits,
        structure_dir=args.structure_dir,
        max_pairs=args.max_pairs,
        seed=args.seed,
        positional_dim=args.positional_dim,
        spatial_mode=args.spatial_mode,
        radius=args.radius,
        k=args.k,
        embedding_mode=args.embedding_mode,
        allow_download=args.allow_download, embedding_device=str(device),
        embedding_batch_size=args.embedding_batch_size,
        max_embedding_batch_tokens=args.max_embedding_batch_tokens,
        residue_embedding_source=residue_source,
        separate_residue_streams=args.feature_fusion == "gated_residue",
    )
    residue_dim, protein_embedding_dim = infer_feature_dims(graphs)

    datasets = {name: ProteinPairDataset(df, graphs) for name, df in split_dfs.items()}
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_graphlet_pairs,
            generator=torch.Generator().manual_seed(args.seed),
        ),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, collate_fn=collate_graphlet_pairs),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, collate_fn=collate_graphlet_pairs),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("variational_ppi")

    benchmark_results: List[Dict[str, object]] = []

    for backbone in backbones:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        start_time = time.perf_counter()

        model = VariationalPPIPredictor(
            residue_dim=residue_dim,
            positional_dim=args.positional_dim,
            hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim,
            backbone_type=backbone,
            dropout=args.dropout,
            protein_embedding_dim=protein_embedding_dim,
            normalize_pooled=args.normalize_pooled,
            feature_fusion=args.feature_fusion,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        console.rule(
            f"[bold cyan]Training VariationalPPIPredictor ({backbone.upper()}, "
            f"emb={args.embedding_mode}, res_dim={residue_dim}, prot_emb_dim={protein_embedding_dim}) on {device}"
        )
        history: List[Dict[str, float]] = []

        with mlflow.start_run(run_name=f"variational_ppi_{backbone}_{args.embedding_mode}"):
            mlflow.log_params(
                {
                    "backbone": backbone,
                    "embedding_mode": args.embedding_mode,
                    "feature_fusion": args.feature_fusion,
                    "residue_dim": residue_dim,
                    "protein_embedding_dim": protein_embedding_dim,
                    "spatial_mode": args.spatial_mode,
                    "radius": args.radius,
                    "k": args.k,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "hidden_dim": args.hidden_dim,
                    "latent_dim": args.latent_dim,
                    "positional_dim": args.positional_dim,
                    "dropout": args.dropout,
                    "normalize_pooled": args.normalize_pooled,
                    "max_grad_norm": args.max_grad_norm,
                    "beta": args.beta,
                    "recon_weight": args.recon_weight,
                    "max_pairs": args.max_pairs,
                    "num_unique_proteins": len(graphs),
                    "train_pairs": len(datasets["train"]),
                    "val_pairs": len(datasets["val"]),
                    "test_pairs": len(datasets["test"]),
                }
            )

            best_auc, best_epoch, best_state = float("-inf"), 0, None
            for epoch in range(1, args.epochs + 1):
                train_metrics = train_one_epoch(
                    model, loaders["train"], optimizer, device, args.beta, args.recon_weight,
                    max_grad_norm=args.max_grad_norm,
                )
                val_metrics = evaluate_split(
                    model,
                    loaders["val"],
                    device,
                    args.beta,
                    args.recon_weight,
                    mc_samples=args.mc_samples,
                    seed=args.seed,
                )

                step_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
                step_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
                mlflow.log_metrics(step_metrics, step=epoch)
                history.append({"epoch": float(epoch), **step_metrics})
                if val_metrics["roc_auc"] > best_auc:
                    best_auc, best_epoch = val_metrics["roc_auc"], epoch
                    best_state = copy.deepcopy(model.state_dict())

                console.print(
                    f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"train_total={train_metrics['total']:.4f} (bce={train_metrics['bce']:.4f}, "
                    f"kl={train_metrics['kl']:.2f}, recon={train_metrics['reconstruction']:.4f}) | "
                    f"val_acc={val_metrics['balanced_accuracy']:.3f} | val_auc={val_metrics['roc_auc']:.3f}"
                )

            # Restore the validation-selected model before touching the test split.
            model.load_state_dict(best_state)
            test_metrics = evaluate_split(
                model,
                loaders["test"],
                device,
                args.beta,
                args.recon_weight,
                mc_samples=args.mc_samples,
                seed=args.seed,
            )
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

            ckpt_path = MODELS_DIR / f"variational_ppi_{backbone}.pt"
            torch.save(
                {
                    "config": model.config,
                    "embedding_mode": args.embedding_mode,
                    "state_dict": model.state_dict(),
                    "test_metrics": test_metrics,
                    "history": history,
                    "selected_epoch": best_epoch,
                },
                ckpt_path,
            )

        elapsed = time.perf_counter() - start_time
        result_entry = {
            "backbone": backbone,
            "embedding_mode": args.embedding_mode,
            "residue_dim": residue_dim,
            "protein_embedding_dim": protein_embedding_dim,
            "train_pairs": len(datasets["train"]),
            "val_pairs": len(datasets["val"]),
            "test_pairs": len(datasets["test"]),
            "unique_proteins": len(graphs),
            "selected_epoch": best_epoch,
            "val_balanced_accuracy": history[best_epoch - 1]["val_balanced_accuracy"],
            "val_roc_auc": best_auc,
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_bce": test_metrics["bce"],
            "test_total_loss": test_metrics["total"],
            "test_kl": test_metrics["kl"],
            "test_reconstruction": test_metrics["reconstruction"],
            "test_probability_std_mean": test_metrics["probability_std_mean"],
            "test_latent_sigma_mean": test_metrics["latent_sigma_mean"],
            "elapsed_seconds": round(elapsed, 2),
            "checkpoint": str(ckpt_path),
        }
        benchmark_results.append(result_entry)

    # Display summary comparison table
    table = Table(title=f"Variational PPI — Multi-Backbone Benchmark ({args.embedding_mode})")
    table.add_column("Backbone", style="bold cyan")
    table.add_column("Emb Mode")
    table.add_column("Val Bal Acc", justify="right")
    table.add_column("Val ROC-AUC", justify="right")
    table.add_column("Test Bal Acc", justify="right")
    table.add_column("Test ROC-AUC", justify="right")
    table.add_column("Test BCE", justify="right")
    table.add_column("Test Recon", justify="right")
    table.add_column("Pred Std (MC)", justify="right")
    table.add_column("Time (s)", justify="right")

    for row in benchmark_results:
        table.add_row(
            str(row["backbone"]).upper(),
            str(row["embedding_mode"]),
            f"{row['val_balanced_accuracy']:.3f}",
            f"{row['val_roc_auc']:.3f}",
            f"{row['test_balanced_accuracy']:.3f}",
            f"{row['test_roc_auc']:.3f}",
            f"{row['test_bce']:.4f}",
            f"{row['test_reconstruction']:.4f}",
            f"{row['test_probability_std_mean']:.4f}",
            f"{row['elapsed_seconds']:.1f}",
        )
    console.print(table)

    summary_path = MODELS_DIR / "variational_ppi_benchmark.json"
    summary_path.write_text(json.dumps(benchmark_results, indent=2) + "\n")
    console.print(f"[bold green]Saved benchmark summary to {summary_path}")
    return benchmark_results


if __name__ == "__main__":
    main()

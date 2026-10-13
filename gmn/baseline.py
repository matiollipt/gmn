"""Traceable baseline, checkpoint 1. No legacy artifacts are overwritten."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.Data.PDBData import protein_letters_3to1

from gmn.paths import BASELINE_DIR, ALPHAFOLD_DIR, TRAIN_FILE, VAL_FILE, TEST_FILE

AA = "ACDEFGHIKLMNPQRSTVWY"
SPLITS = {"train": TRAIN_FILE, "val": VAL_FILE, "test": TEST_FILE}
LABELS = {"train": "Train", "val": "Validation / Eval", "test": "Test"}
VERSION = 1


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def build_registry(splits):
    """One row per (split, accession); references use one-based CSV data rows."""
    records, references, sequences = {}, [], {}
    conflicts = []
    for split, path in splits.items():
        source_hash = digest(path)
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"InteractorA", "InteractorB", "SequenceA", "SequenceB", "Label"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path}: missing columns {required - set(df.columns)}")
        if not df.Label.isin(["0", "1"]).all():
            raise ValueError(f"{path}: labels must be 0 or 1")
        for row, item in enumerate(df.to_dict("records"), 1):
            for side in "AB":
                pid, seq = item[f"Interactor{side}"], item[f"Sequence{side}"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+", pid):
                    raise ValueError(f"Invalid accession at {split}:{row}:{side}")
                if pid in sequences and sequences[pid] != seq:
                    conflicts.append({"uniprot_id": pid, "split": split,
                                      "pair_row": row, "side": side,
                                      "previous_sequence": sequences[pid], "sequence": seq})
                sequences[pid] = seq
                key = (split, pid)
                if key not in records:
                    records[key] = dict(uniprot_id=pid, split=split, sequence=seq,
                                        sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                                        source_csv=str(Path(path).resolve()), source_csv_sha256=source_hash,
                                        length=len(seq), participation=0)
                    records[key].update({f"fraction_{aa}": seq.count(aa) / len(seq) if seq else 0 for aa in AA})
                records[key]["participation"] += 1
                references.append(dict(uniprot_id=pid, split=split, pair_row=row, side=side))
    registry = pd.DataFrame(records.values()).sort_values(["split", "uniprot_id"]).reset_index(drop=True)
    return registry, pd.DataFrame(references), pd.DataFrame(conflicts)


def validate_structure(path, sequence):
    """Strict matched-chain validation; coverage includes all polymer residues."""
    result = dict(eligible=False, exclusion_reason="", structure_path=str(Path(path).resolve()),
                  structure_sha256="", coverage=0.0, mean_plddt=None, min_plddt=None,
                  fraction_plddt_below_50=None, structure_sequence="")
    if not 1 <= len(sequence) <= 1500:
        result["exclusion_reason"] = "sequence_length_outside_1_1500"
        return result
    if any(a not in AA for a in sequence):
        result["exclusion_reason"] = "nonstandard_dataset_residue"
        return result
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        result["exclusion_reason"] = "missing_structure"
        return result
    result["structure_sha256"] = digest(path)
    try:
        structure = PDBParser(QUIET=True, PERMISSIVE=False).get_structure("protein", path)
        models = list(structure)
        if len(models) != 1:
            result["exclusion_reason"] = "multiple_models"
            return result
        chains = list(models[0])
        if len(chains) != 1:
            result["exclusion_reason"] = "not_one_chain"
            return result
        # Water is not a protein residue; all other residues must be standard.
        residues = [r for r in chains[0] if r.id[0] != "W"]
        if not residues or any(r.id[0] != " " or r.resname not in protein_letters_3to1 for r in residues):
            result["exclusion_reason"] = "nonstandard_structure_residue"
            return result
        observed = "".join(protein_letters_3to1[r.resname] for r in residues)
        result["structure_sequence"] = observed
        result["coverage"] = min(len(residues) / len(sequence), 1.0)
        if observed != sequence:
            result["exclusion_reason"] = "sequence_mismatch"
            return result
        if any("CA" not in r for r in residues):
            result["exclusion_reason"] = "missing_ca"
            return result
        if any(r.is_disordered() or r["CA"].is_disordered() for r in residues):
            result["exclusion_reason"] = "ambiguous_alternate_location"
            return result
        coords = np.array([r["CA"].coord for r in residues])
        confidence = np.array([r["CA"].bfactor for r in residues])
        if not np.isfinite(coords).all() or not np.isfinite(confidence).all():
            result["exclusion_reason"] = "nonfinite_structure"
            return result
        if ((confidence < 0) | (confidence > 100)).any():
            result["exclusion_reason"] = "confidence_outside_0_100"
            return result
        result.update(eligible=True, mean_plddt=float(confidence.mean()),
                      min_plddt=float(confidence.min()),
                      fraction_plddt_below_50=float((confidence < 50).mean()))
    except Exception as error:
        result["exclusion_reason"] = "pdb_parse_error"
        result["validation_error"] = f"{type(error).__name__}: {error}"
    return result


def fetch_one(pid, directory):
    # Existing downloader records URL/version receipts for new downloads.
    from gmn.pdb_utils import download_alphafold, AlphaFoldRateLimitError
    try:
        download_alphafold(pid, directory)
        return None
    except Exception as error:
        return {"uniprot_id": pid, "error": f"{type(error).__name__}: {error}",
                "rate_limited": isinstance(error, AlphaFoldRateLimitError),
                "retry_after": getattr(error, "retry_after", None)}


def audit(args, run):
    if (run / "sample_manifest.json").exists():
        raise ValueError("This run is frozen. Use a new run ID for a new audit.")
    registry, refs, conflicts = build_registry(SPLITS)
    registry.to_csv(run / "registry.csv", index=False)
    refs.to_csv(run / "pair_references.csv", index=False)
    if not conflicts.empty:
        conflicts.to_csv(run / "sequence_conflicts.csv", index=False)
        raise ValueError("Conflicting sequences: see sequence_conflicts.csv. Audit blocked.")
    overlap = registry.groupby("uniprot_id").split.nunique()
    if (overlap > 1).any():
        registry[registry.uniprot_id.isin(overlap[overlap > 1].index)].to_csv(run / "split_overlaps.csv", index=False)
        raise ValueError("Protein overlap between source splits. Audit blocked.")
    structure_dir = Path(args.structure_dir)
    # Fetches are isolated to the run; existing files remain untouched.
    downloaded = run / "structures"
    downloaded.mkdir(exist_ok=True)
    candidates = registry[registry.length.between(1, 1500) & registry.sequence.map(lambda s: all(a in AA for a in s))]
    missing = sorted(pid for pid in candidates.uniprot_id if not (structure_dir / f"{pid}.pdb").is_file()
                     and not (downloaded / f"{pid}.pdb").is_file())
    failure_log = run / "download_failures.jsonl"
    # Retain errors from interrupted/retried retrievals as historical evidence.
    history = [json.loads(line) for line in failure_log.read_text().splitlines()] if failure_log.exists() else []
    failures, attempted, retrieval_status = [], 0, "cache_only"
    if args.fetch_missing:
        retrieval_status = "all_candidates_attempted"
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            # Submit only one bounded batch so a rate limit cannot leave thousands queued.
            for offset in range(0, len(missing), args.workers):
                batch = missing[offset:offset + args.workers]
                for failure in pool.map(lambda pid: fetch_one(pid, downloaded), batch):
                    attempted += 1
                    if failure:
                        failures.append(failure)
                        with failure_log.open("a") as log:
                            log.write(json.dumps(failure) + "\n")
                        if len(failures) <= 3:
                            print(failure["error"], flush=True)
                if any(f.get("rate_limited") for f in failures):
                    retrieval_status = "interrupted_rate_limit"
                    break
                if offset % 100 < args.workers:
                    print(f"Fetched/attempted {attempted}/{len(missing)}; failures={len(failures)}", flush=True)
    write_json(run / "download_failures.json", history + failures)
    rate_limited_ids = {f["uniprot_id"] for f in history + failures if f.get("rate_limited") or "HTTP 429" in f.get("error", "")}
    details = []
    for row in registry.itertuples():
        cached = structure_dir / f"{row.uniprot_id}.pdb"
        path = cached if cached.is_file() else downloaded / cached.name
        detail = validate_structure(path, row.sequence)
        if detail["exclusion_reason"] == "missing_structure" and row.uniprot_id in rate_limited_ids:
            detail["exclusion_reason"] = "structure_retrieval_rate_limited"
        receipt = path.with_suffix(".provenance.json")
        provenance = json.loads(receipt.read_text()) if receipt.is_file() else {}
        valid_receipt = provenance.get("sha256") == detail["structure_sha256"] and bool(detail["structure_sha256"])
        detail.update(structure_url=provenance.get("url", "") if valid_receipt else "",
                      structure_version=provenance.get("version", "") if valid_receipt else "",
                      structure_provenance="download_receipt" if valid_receipt else
                      ("cached_unknown_origin" if detail["structure_sha256"] else "unavailable"),
                      confidence_semantics="AlphaFold pLDDT" if valid_receipt else "B-factor; pLDDT assumed for AlphaFold cache")
        details.append(detail)
    eligibility = pd.concat([registry, pd.DataFrame(details)], axis=1)
    eligibility.to_csv(run / "eligibility.csv", index=False)
    eligibility[~eligibility.eligible].to_csv(run / "exclusions.csv", index=False)
    manifest = dict(version=VERSION, sources={s: {"path": str(p), "sha256": digest(p)} for s, p in SPLITS.items()},
                    structure_dir=str(structure_dir.resolve()), fetch_missing=args.fetch_missing,
                    source_rows=len(refs) // 2, protein_count=len(registry),
                    registry_sha256=digest(run / "registry.csv"), eligibility_sha256=digest(run / "eligibility.csv"),
                    pair_references_sha256=digest(run / "pair_references.csv"))
    manifest["retrieval_status"] = retrieval_status
    manifest["retrieval_attempted_this_audit"] = attempted
    manifest["missing_candidates_at_start"] = len(missing)
    manifest["retrieval_complete"] = not missing or retrieval_status == "all_candidates_attempted"
    manifest["implementation_sha256"] = digest(__file__)
    manifest["downloader_sha256"] = digest(Path(__file__).with_name("pdb_utils.py"))
    manifest["dependencies"] = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "biopython"]}
    write_json(run / "audit_manifest.json", manifest)
    print(eligibility.groupby("split").eligible.agg(["size", "sum"]).to_string())


def verify_audit(run):
    manifest = json.loads((run / "audit_manifest.json").read_text())
    if manifest["version"] != VERSION:
        raise ValueError("Audit implementation version changed; use a new run ID")
    if manifest.get("implementation_sha256") != digest(__file__):
        raise ValueError("Audit implementation changed; use a new run ID")
    if manifest.get("downloader_sha256") != digest(Path(__file__).with_name("pdb_utils.py")):
        raise ValueError("Downloader implementation changed; use a new run ID")
    dependencies = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "biopython"]}
    if manifest.get("dependencies") != dependencies:
        raise ValueError("Audit dependencies changed; use a new run ID")
    for source in manifest["sources"].values():
        if digest(source["path"]) != source["sha256"]:
            raise ValueError("Source CSV changed; use a new run ID")
    for filename, key in [("registry.csv", "registry_sha256"), ("eligibility.csv", "eligibility_sha256"),
                          ("pair_references.csv", "pair_references_sha256")]:
        if digest(run / filename) != manifest[key]:
            raise ValueError(f"Audit artifact changed: {filename}")
    eligible = pd.read_csv(run / "eligibility.csv", keep_default_na=False)
    for row in eligible[eligible.eligible].itertuples():
        if not Path(row.structure_path).is_file() or digest(row.structure_path) != row.structure_sha256:
            raise ValueError(f"Structure changed: {row.uniprot_id}")
    return eligible


def select_sample(eligibility, count, seed):
    rng = np.random.default_rng(seed)
    parts, summary = [], {}
    for split in SPLITS:
        available = eligibility[(eligibility.split == split) & eligibility.eligible].sort_values("uniprot_id")
        size = min(count, len(available))
        selected = available.iloc[np.sort(rng.choice(len(available), size, replace=False))].copy()
        # Local artifact index; accession remains authoritative.
        parts.append(selected)
        summary[split] = {"full": int((eligibility.split == split).sum()), "eligible": len(available),
                          "selected": size, "requested": count, "shortfall": count - size}
    result = pd.concat(parts, ignore_index=True)
    result.insert(0, "embedding_row", np.arange(len(result)))
    return result, summary


def make_figures(run, eligibility, selected, summary, provisional=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"train": "#3274A1", "val": "#BE8A22", "test": "#A95886"}

    def save(fig, name):
        fig.savefig(figures / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(figures / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    x = np.arange(3)
    for i, (population, color) in enumerate([( "full", "#999999"), ("eligible", "#3274A1"), ("selected", "#BE8A22")]):
        values = [summary[s][population] for s in SPLITS]
        label = "Preview" if provisional and population == "selected" else population.title()
        if provisional and population == "eligible":
            label = "Known eligible"
        bars = ax.bar(x + (i - 1) * .24, values, width=.24, color=color, label=label)
        ax.bar_label(bars, fontsize=9)
    ax.set_xticks(x, [LABELS[s] for s in SPLITS])
    ax.set_ylabel("Unique proteins")
    ax.set_title("Incomplete structure audit: cache coverage" if provisional else "Matched structural baseline: population flow")
    ax.legend(loc="upper right")
    save(fig, "sample_flow")
    reasons = eligibility.loc[~eligibility.eligible].groupby("exclusion_reason").size().sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3, len(reasons) * .5)), layout="constrained")
    ax.barh(reasons.index.str.replace("_", " "), reasons.values, color="#3274A1")
    ax.set_xlabel("Excluded proteins (one primary reason per protein)")
    ax.set_title("Structural eligibility exclusions")
    save(fig, "exclusion_reasons")
    stats = []
    for feature, label, filename in [("length", "Sequence length (residues)", "length_bias"),
                                     ("participation", "Interaction endpoint occurrences", "participation_bias")]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, split in zip(axes, SPLITS):
            for name, frame, style in [("Full", eligibility[eligibility.split == split], "-"),
                                       ("Eligible", eligibility[(eligibility.split == split) & eligibility.eligible], "--"),
                                       ("Preview" if provisional else "Selected", selected[selected.split == split], ":")]:
                values = np.sort(frame[feature].to_numpy(dtype=float))
                if len(values):
                    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                            color=colors[split], linestyle=style, label=f"{name} (n={len(values):,})")
                    stats.append(dict(split=split, population=name, feature=feature, n=len(values),
                                      mean=float(values.mean()), median=float(np.median(values))))
                else:
                    ax.plot([], [], color=colors[split], linestyle=style, label=f"{name} (n=0)")
            ax.set_title(LABELS[split])
            ax.set_xlabel(label)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.03)
            ax.legend(fontsize=8, loc="lower right")
        axes[0].set_ylabel("Cumulative fraction of proteins")
        save(fig, filename)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    composition = []
    for ax, split in zip(axes, SPLITS):
        rows = []
        for name, frame in [("Full", eligibility[eligibility.split == split]),
                            ("Eligible", eligibility[(eligibility.split == split) & eligibility.eligible]),
                            ("Selected", selected[selected.split == split])]:
            values = frame[[f"fraction_{aa}" for aa in AA]].mean().to_numpy() if len(frame) else np.full(20, np.nan)
            rows.append(values)
            composition.extend(dict(split=split, population=name, amino_acid=aa,
                                    mean_fraction=value, n=len(frame)) for aa, value in zip(AA, values))
        image = ax.imshow(rows, vmin=0, vmax=.15, cmap="Blues", aspect="auto")
        ax.set_xticks(range(20), list(AA), fontsize=8)
        ax.set_yticks(range(3), ["Full", "Known eligible" if provisional else "Eligible", "Preview" if provisional else "Selected"])
        ax.set_title(LABELS[split])
        ax.set_xlabel("Amino acid")
    fig.colorbar(image, ax=axes, label="Mean per-protein residue fraction", shrink=.8)
    save(fig, "composition_bias")
    pd.DataFrame(stats).to_csv(run / "distribution_summary.csv", index=False)
    pd.DataFrame(composition).to_csv(run / "composition_summary.csv", index=False)


def sample(args, run):
    eligibility = verify_audit(run)
    audit_manifest = json.loads((run / "audit_manifest.json").read_text())
    if not audit_manifest["retrieval_complete"]:
        selected, summary = select_sample(eligibility, args.count, args.seed)
        selected.to_csv(run / "preview_registry.csv", index=False)
        make_figures(run, eligibility, selected, summary, provisional=True)
        write_json(run / "preview_summary.json", summary)
        (run / "checkpoint1.md").write_text(
            "# Checkpoint 1: incomplete structure audit\n\n"
            "Structure retrieval is incomplete. The preview is **not a frozen sample**.\n"
            "Known eligible counts and preview shortfalls describe this cache only.\n"
            "They do not establish the number of eligible proteins in the full splits.\n\n"
            "```json\n" + json.dumps(summary, indent=2) + "\n```\n\n"
            "Review eligibility.csv, exclusions.csv, download_failures.json and figures/.\n"
            "Retry audit --fetch-missing after the service rate limit clears, then sample.\n"
            "Original CSVs, embeddings, and graphs remain untouched. Later checkpoints have not started.\n")
        raise ValueError("Retrieval incomplete: preview artifacts written; sample cannot be frozen")
    selected, summary = select_sample(eligibility, args.count, args.seed)
    manifest_path = run / "sample_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (previous["count"] != args.count or previous["seed"] != args.seed
                or digest(run / "audit_manifest.json") != previous["audit_sha256"]
                or digest(run / "selected_registry.csv") != previous["selected_sha256"]):
            raise ValueError("Frozen sample differs; use a new run ID")
        print("Frozen sample verified")
        return
    selected.to_csv(run / "selected_registry.csv", index=False)
    write_json(manifest_path, dict(version=VERSION, count=args.count, seed=args.seed, summary=summary,
                                   audit_sha256=digest(run / "audit_manifest.json"),
                                   selected_sha256=digest(run / "selected_registry.csv")))
    make_figures(run, eligibility, selected, summary)
    report = ["# Checkpoint 1: audit and frozen sample", "",
              "Authoritative identities are UniProt accessions. Pair rows are one-based data rows (header excluded).",
              "Sampling: sorted accessions, NumPy default_rng, seed 42 by default, without replacement.", "",
              "| Split | Full | Eligible | Selected | Shortfall |", "|---|---:|---:|---:|---:|"]
    report += [f"| {LABELS[s]} | {v['full']} | {v['eligible']} | {v['selected']} | {v['shortfall']} |" for s, v in summary.items()]
    report += ["", "## Limitations", "",
               "Eligibility measures exact sequence-matched structures in the audited cache, including this run's downloads.",
               "Missing downloads are availability exclusions, not evidence that the proteins lack structures.",
               "Primary exclusion reasons are mutually exclusive; length and standard-residue checks precede structure checks.",
               "Composition summaries weight each protein equally. Participation counts endpoint occurrences in the original pairs.",
               "Length and participation ECDFs compare selected, eligible, and full populations. Empty populations have no curve.",
               "Cached structures without hash-matched download receipts have unknown origin; their B-factors are only assumed to be pLDDT.",
               "Structural-availability filtering can bias length, composition, and participation; these figures do not establish biological groups.",
               "", "Checkpoint 2 and subsequent stages await review. No embeddings or GIN model have been generated."]
    (run / "checkpoint1.md").write_text("\n".join(report) + "\n")
    write_json(run / "checksums.json", {str(p.relative_to(run)): digest(p) for p in sorted(run.rglob("*"))
                                       if p.is_file() and p.name != "checksums.json" and "structures" not in p.parts})
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["audit", "sample", "sequence", "graphlets", "gin", "eda"], required=True)
    parser.add_argument("--run-id", default="checkpoint1")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--structure-dir", type=Path, default=ALPHAFOLD_DIR)
    parser.add_argument("--fetch-missing", action="store_true", help="Retrieve every eligible-length missing structure into the run")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id) or args.count < 1 or not 1 <= args.workers <= 16:
        parser.error("Use a safe run ID, positive count, and 1–16 workers")
    run = BASELINE_DIR / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    if args.stage not in {"audit", "sample"}:
        parser.error("Stages sequence/graphlets/gin/eda are pending Checkpoint 1 review")
    try:
        {"audit": audit, "sample": sample}[args.stage](args, run)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"Baseline stopped: {error}\n")


if __name__ == "__main__":
    main()

# Matched protein baseline — review checkpoints

The baseline uses the original `train.csv`, `val.csv`, and `test.csv` in
`gmn.paths`. It never replaces existing graphs, embeddings, or notebooks.
`val` is displayed as “Validation / Eval.” Outputs live in
`data/processed/baseline_v1/<run_id>/`; these large artifacts are gitignored.

Only **Checkpoint 1** is implemented in this change. The requested `sequence`,
`graphlets`, `gin`, and `eda` stage names stop explicitly until the preceding
checkpoint is reviewed. Existing embedding and graph feature bugs are not yet
corrected; legacy artifacts must not be used for the matched baseline.

## Audit and sample

```bash
uv run python -m gmn.baseline --stage audit --run-id matched-20261012 --fetch-missing --workers 8
uv run python -m gmn.baseline --stage sample --run-id matched-20261012
```

To inspect only existing structures, omit `--fetch-missing`. Missing structures
will be recorded as unresolved availability exclusions. An incomplete audit
produces `preview_registry.csv` and figures rather than freezing a sample.
HTTP 429 stops retrieval after the current bounded batch, records Retry-After
when supplied, and preserves historical failure logs. Retry after the service
limit clears; do not interpret rate limits as structural absence. New downloads
are stored in the run's `structures/` directory. The existing downloader is used
and now writes SHA-256-matched URL/version receipts. Files without receipts
remain marked `cached_unknown_origin`; B-factors in those files cannot establish
pLDDT provenance.

The audit requires sequence columns, validates labels and accession filenames,
and stops on conflicting sequences or protein overlap between splits. Protein
records retain their original sequences, source CSV hashes, composition and
interaction endpoint counts. `pair_references.csv` records every originating
endpoint, with **one-based data-row numbers**, excluding the CSV header.

Eligibility requires 1–1,500 standard residues, exactly one model and chain,
exact sequence correspondence, an unambiguous Cα atom at each residue, finite
coordinates and confidence values in [0,100]. Water is ignored. Modified/unknown
residues and alternative conformations are rejected. Coverage is a length ratio;
sequence equality is a separate mandatory check. No confidence threshold is
used. Each exclusion has one primary reason; dataset sequence checks precede
structure checks.

Selection uses sorted accessions and `numpy.random.default_rng(42)`, drawing
without replacement in train/val/test order. Fewer eligible proteins produce a
reported shortfall, with all eligible proteins retained. This does not relax
eligibility. `embedding_row` is artifact-local and never replaces UniProt ID.

## Review artifacts

- `registry.csv`, `pair_references.csv`: identities and source lineage.
- `eligibility.csv`, `exclusions.csv`, `download_failures.json`: audit decisions.
- `selected_registry.csv`, `sample_manifest.json`: frozen selection and SHA-256.
- `preview_registry.csv`, `preview_summary.json`: cache-only preview when
  retrieval is incomplete; these cannot feed representation generation.
- `checkpoint1.md`: population counts and material limitations.
- `figures/`: PNG and SVG population flow, exclusions, length and participation
  ECDFs, and amino acid composition heatmaps. Empty populations have no curve.
- `distribution_summary.csv`, `composition_summary.csv`: exported figure data.
- `audit_manifest.json`, `checksums.json`: provenance and artifact integrity.

Audits may be repeated before selection to retry downloads; downloaded files
are reused. Once selected, the run is immutable: use a new run ID to re-audit.
Sample resumption checks source CSVs, audit tables, pair references, eligible
PDB hashes, audit manifest, seed/count, and frozen sample checksum. Changes
stop the pipeline rather than silently invalidate downstream representations.

```bash
uv run python -m unittest discover -s tests -v
```

Tests use synthetic PDBs and CSVs for sequence conflicts, endpoint mappings,
strict chain/sequence/Cα validation, missing structures, deterministic sampling,
split retention, insufficient eligibility, identity round-trips, and changed
source detection. They do not download structures or invoke a model.

## Next checkpoint after review

Correct and pin ProtBERT residue/token alignment and pooling; rebuild contact
graphs with uppercase residue mapping; add exact ORCA graphlets with pinned
provenance and license. Run the 10-protein-per-split smoke benchmark before any
full representation generation. CUDA is unavailable in the audited environment.
The full executed notebook and explorer belong to Checkpoint 4.

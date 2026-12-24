# Cached neighborhood fingerprints for protein interactions

The biological question is whether two proteins interact. This model combines
local residue geometry, sequence patterns at the same residues, and broader
protein context to predict a binary protein–protein interaction (PPI) dataset
label. A negative label does not prove that an interaction is impossible.
Within-protein residue contacts are distinct from an intermolecular interface.
This release does not train an interface-contact decoder or an outer protein
similarity network.

## Representations

The existing validated graph adapter supplies 20 amino-acid one-hot channels,
16 sinusoidal sequence-position channels, C-alpha coordinates, and distance
attributes in ångströms (Å). One ångström is 0.1 nanometres. Graph edges combine
strict spatial contacts below 8 Å with consecutive sequence neighbors. A two-layer
graph convolutional network (GCN) uses the existing weights `exp(-distance / 8)`;
the 8 Å distance-weight scale remains fixed even in graph-radius sensitivity tests.
ReLU activations and dropout follow both layers.

For each central residue, define spatial sets at strict radii 8, 12, and 16 Å,
always including the center. These are neighborhoods, not exact graphlet
isomorphism classes. Sequence indices are retained, including noncontiguous
membership and consistently permuted graph storage. The GCN runs once on the
**full protein**, so neighborhood descriptors include propagated full-graph
context rather than isolated-subgraph encodings.

| Representation | Default dimensions |
| --- | --- |
| GCN residue states | N × 128 |
| Central + neighborhood-mean structure | N × 3 × 256 |
| Frozen full-sequence ProtBERT residue states | L × 1,024 |
| Central + neighborhood-mean sequence | N × 3 × 2,048 |
| Mean structure + mean full sequence context | 1,152 |
| Each projected branch | N × 3 × 128 |
| Mean + maximum pooled protein fingerprint | 256 |
| Pair product + absolute difference | 512 |

N is the number of represented residues and L the full sequence length; validated
production PDBs currently require exact full-sequence correspondence. Sequence
embeddings are numerical representations, not identified biochemical properties.

Each independent projection is `Linear → GELU → Dropout → Linear → LayerNorm`.
GELU is a smooth nonlinear activation; LayerNorm rescales channels within a vector.
Hidden width is 256, output width 128, and dropout 0.1. Three softmax modality
weights sum to one for each center and scale. A second softmax combines scales.
Mean and maximum pooling summarize residues, then a shared multilayer perceptron
(MLP) maps the symmetric pair features to a logit. A sigmoid converts the logit
to a predicted probability. Pair order has exactly identical evaluation outputs.
Dropout is disabled in evaluation; there is no variational bottleneck or reported
latent-sampling uncertainty in this model.

## Run the two stages

Canonical paths are defined in `gmn.paths`. No existing commands or checkpoint
formats are replaced. New readers explicitly recognize the deterministic family.

```bash
uv run scripts/train_fingerprint.py structural
uv run scripts/train_fingerprint.py cache --generate-embeddings --allow-download
uv run scripts/train_fingerprint.py fusion
```

Structural training uses only training labels and a temporary structure-only
interaction head. The selected checkpoint maximizes **validation average
precision (AP)**. AP summarizes precision across recall levels and depends on
label prevalence. The cache step freezes the selected GCN, enters evaluation
mode, and encodes eligible proteins across all splits without fitting on their
labels. ProtBERT also stays frozen. The fusion stage learns only projections,
gates and the final classifier. Each pair batch deduplicates proteins.

Defaults for both stages: AdamW optimization, weight decay `1e-4`, 8 pairs per
batch, at most 30 epochs, early stopping after 5 epochs without AP improvement.
Learning rates are `1e-3` and `3e-4`, respectively. Use `--epochs`, `--patience`,
`--batch-size`, `--structural-lr`, `--fusion-lr`, `--weight-decay`, `--seed`,
and `--device` to override them. CPU reproducibility is tested; GPU scatter
operations can emit nondeterminism warnings on some hardware/library versions.

`--config settings.json` supplies `FingerprintConfig` fields, for example:

```json
{
  "structural_dim": 128,
  "projection_hidden": 256,
  "projection_dim": 128,
  "radii": [8.0, 12.0, 16.0],
  "dropout": 0.1,
  "feature_dropout": 0.0
}
```

Set `embedding_revision` to a specific local or Hugging Face revision for a
predeclared production experiment. The default `main` is resolved when the model
loads; its resolved revision and full weight hash are recorded and checked.
Full-sequence tokenization must produce exactly L+2 tokens with no truncation;
special boundary tokens are excluded. The sequence cache is independent of GCN
weights. Downloading requires `--allow-download`; `--generate-embeddings` is a
separate explicit request for embedding inference. Legacy `.pt` sequence files
without provenance are not silently imported. With existing valid assets, run
`cache` without either flag. PDB downloading remains the existing preparation
workflow, not a side effect of these commands.

Before fitting, audit unordered pair duplicates (within and across splits), label
conflicts, self-pairs, inconsistent sequences, and protein overlap. Invalid pairs
or sequence conflicts fail rather than being silently repaired. Protein overlap
is reported; the supplied assignments are preserved. Structure validation reuses
the existing exact-sequence eligibility checks. Protein exclusion reasons and
per-split/per-label pair attrition are exported. A structure-only stage can retain
more pairs than fusion when sequence embeddings are missing; matched ablations
and the full two-stage benchmark use the common eligible cohort throughout.

## Persistent caches and checkpoints

`data/processed/fingerprints_v1/sequence/` contains full-sequence embeddings.
`data/processed/fingerprints_v1/graphs/<graph-settings-hash>/` reuses validated
residue graphs across training batches, checking the current PDB hash on lookup.
`data/processed/fingerprints_v1/<encoder-hash>/` contains frozen residue states,
neighborhood descriptors, compressed sparse row (CSR) memberships, sequence
indices, residue identities, coordinates, global context, and provenance.
CSR stores all members in a flat tensor plus offsets for each center.

Caches are **before trainable projections**. Changing projection widths or
downstream modality weights reuses upstream assets. Compatibility includes:

- Schema version, sequence and structure hashes, and actual graph tensor hashes.
- Encoder parameter hash, graph settings and neighborhood radii.
- Embedding model, requested/resolved revision, weight hash, tokenization version,
  and actual sequence tensor hash.

Missing, incompatible, corrupt or incomplete entries are rebuilt individually by
`build_cache`; fusion training refuses inconsistent upstream identities. Changed
structures/embeddings are checked against live sources at CLI startup. Changing
neighborhood radii requires rebuilding those descriptors; single-scale ablations
can select a scale already stored in a multiscale cache.

Disk shards are bounded by serialized bytes (default 64 MiB), with an index and
a bounded least-recently-used (LRU) reader (default 128 MiB of serialized shard
contents; Python/returned-tensor overhead is additional). Set `--max-shard-mb`
and `--memory-mb` explicitly for available memory. Oversized individual proteins
fail with an actionable bound error. Distances require O(N²) temporary memory for
one protein; pair batches never create a cross-protein distance matrix.
Lazy reads validate sparse memberships without recomputing dense geometry.

The cache is single-writer. Shards are immutable and their hashes checked on load;
an atomic index replacement publishes completed writes. An interrupted build can
leave unreferenced shards; old shards remain after updates so existing readers
are not invalidated. Disk footprint reports both active and total shard bytes.
Do not delete old shards while readers hold old indexes. Concurrent writers are
unsupported. Cache lookups clone tensors to protect originals from masking.

New checkpoints contain full configuration, training settings, upstream hashes,
cache identifier, exact split rows and hashes, selected epoch, validation metrics,
threshold, histories and runtime. Final runs also export test predictions,
metrics, reliability bins/figure, and a JSON manifest. Fingerprint exports retain
sequence mappings and memberships; learned fingerprints are not unique biological
identifiers. `load_checkpoint` reads these tensor-only dictionaries independently
of existing variational checkpoint readers.

## Evaluation and comparisons

The decision threshold maximizes validation balanced accuracy only; ties use the
highest threshold. Test metrics are AP, ROC-AUC, balanced accuracy, precision,
recall and Brier score. ROC-AUC measures ranking across false/true-positive rates;
balanced accuracy averages recall for both classes. Precision is the positive
label fraction among predicted positives, and recall the recovered positive-label
fraction. Brier score is mean squared probability error (lower is better).
Reliability uses ten fixed probability bins with counts, comparing predicted
probabilities with positive-label fractions; sparse bins are noisy.

```bash
# Matched fusion comparisons using one fixed selected structural encoder
uv run scripts/train_fingerprint.py fusion --compare-variants
# Retrain BOTH stages for each of seeds 42, 43, 44 on the common cohort
uv run scripts/train_fingerprint.py fusion --benchmark-two-stage
```

Both runners include structure-only, sequence-only, no global context, equal-weight
fusion, learned fusion, and each single scale. Single-modality models exclude
global context because it contains both modalities; excluded inputs cannot leak
through gate prediction. All variants use the same pairs and maximum training
budgets, with validation-based early stopping. Mean and sample standard deviation
across seeds describe variability, not confidence intervals. Seeds are fixed in
advance, never chosen from test results. Freeze the intended configuration using
validation before interpreting test comparisons. Improved accuracy is an
experimental outcome, not a software acceptance condition.

## Shared APIs and explanations

| API | Purpose |
| --- | --- |
| `FingerprintConfig`, `TrainingConfig` | Validated model and optimizer settings |
| `neighborhoods`, `build_record` | Mapped spatial sets and frozen online features |
| `build_sequence_cache`, `build_cache`, `FingerprintCache` | Provenance-aware lazy assets |
| `CachedPairs` | Unique-protein pair batching |
| `StructuralPredictor`, `FusionPredictor`, `fit` | Two training stages |
| `evaluate`, `save_run`, `compare_variants`, `benchmark_two_stage` | Predictions and experiments |
| `explain_pair`, `mask_neighborhoods`, `structural_intervention` | Mapped sensitivities and interventions |

`explain_pair` returns modality/scale weights, absolute input×gradient
sensitivities per center/scale, global-context sensitivity, branch/scale-removal
score changes, and top-ranked versus reproducible equal-size random masks.
Gradients are taken with respect to cloned cached features and do not accumulate
parameter gradients. Branch removal also removes inputs from gate prediction.

Cached-feature masking changes a numerical input while keeping coordinates and
global context fixed. A structural intervention instead rebuilds graph connectivity
and distances and recomputes the frozen GCN/descriptors. It must never reuse the
old structural cache. Neither operation is a biological mutation experiment.
Pass `allow_structural_intervention=True` to prediction when intentionally testing
a changed graph construction configuration; normal prediction rejects that mismatch.
Gates and gradients describe model behavior, not causal binding residues.

## Offline verification and notebooks

The [synthetic workflow audit](../notebooks/synthetic_ppi_workflow_audit.ipynb) runs the two-stage pipeline on invented proteins and random sequence vectors. Its embeddings are **not ProtBERT**, and its scores do not measure biological performance. The [real-data baseline](../notebooks/variational_ppi_baseline.ipynb) presents the deterministic fingerprint model and the independent variational GNN approach on curated PPI splits. Downloads, embedding inference, cache generation, deterministic training, variational training, and declared-seed comparisons have explicit controls. Outputs go to `notebooks/outputs/fingerprints/` and are ignored by Git.

The fingerprint cache now sorts sequences by length and batches frozen ProtBERT inference under `--embedding-batch-size` and `--max-batch-tokens`. `--device auto` prefers CUDA and warns on CPU fallback; `--device cuda` fails if CUDA is unavailable. Long sequences are rejected when they exceed the model's positional limit rather than truncated.

```bash
# Run offline regression tests for the model and cache.
uv run --group notebooks python -m unittest discover -s tests -v
# Execute the bounded synthetic audit and save its notebook outputs.
uv run --group notebooks jupyter nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.timeout=240 notebooks/synthetic_ppi_workflow_audit.ipynb
```

EDA covers split integrity, coverage, attrition, neighborhood sizes/overlap,
confidence when available, disk footprint, 3-D samples, branch magnitudes and PCA
fit only on training proteins. Training shows dimensions, freezing, provenance,
learning curves, three-seed comparisons, runtime and predictions. Explainability
compares gates, mapped sensitivity, branch removal and random masks, and explicitly
recomputes structural interventions. The original variational reference is retained.

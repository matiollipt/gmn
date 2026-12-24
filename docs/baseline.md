# A traceable baseline for comparing protein representations

A **baseline** is a reference method or experiment against which later methods are compared. The planned matched baseline compares ways of representing proteins, including sequence vectors, structural graph features, and learned graph representations. “Matched” means using the same selected proteins across representations so that a difference in results is less likely to arise simply from different biological inputs.

Only **Checkpoint 1**, the data and structure audit followed by protein sampling, is implemented in [gmn.baseline](../gmn/baseline.py). An **audit** checks inputs and records why proteins are retained or excluded. Later stage names (`sequence`, `graphlets`, `gin`, and `eda`) stop explicitly until their preceding review requirements are met. This workflow is separate from the [variational training CLI](../scripts/train_variational_ppi.py), which selects its own eligible pairs.

The baseline reads the canonical processed splits defined in [gmn.paths](../gmn/paths.py), preserving each protein's original split. Training, validation, and test are respectively used for fitting model parameters, selecting model settings, and evaluating the selected procedure. Outputs are stored under `data/processed/baseline_v1/<run_id>/`, where the run identifier separates independent audit records. Existing graphs, embeddings, and notebooks are not replaced.

## Why audit before comparing models?

A protein may have a sequence in the benchmark but lack a usable structure. A downloaded structure may also differ from the supplied sequence. Without a common eligibility rule, a sequence method and a structure method could be evaluated on different protein populations. Differences in sequence length, amino acid composition, or interaction frequency could then be mistaken for differences between methods.

The audit records **provenance**, the source and transformation history of each input, and **eligibility**, whether a protein satisfies the declared sequence and structure rules. Eligibility here means suitable for this experiment; it is not a measure of biological importance or a guarantee of accurate structure prediction.

## Audit and select proteins

```bash
uv run python -m gmn.baseline --stage audit --run-id matched-20261012 --fetch-missing --workers 8
uv run python -m gmn.baseline --stage sample --run-id matched-20261012
```

Omit `--fetch-missing` to inspect only local structures. Missing structures are then unresolved availability exclusions. An incomplete audit produces preview tables and figures rather than a frozen selection. A **frozen selection** is a saved list of protein identities and inputs intended to remain unchanged for subsequent comparisons.

HTTP 429 means that the structure service has limited the request rate. Retrieval stops after the current bounded batch, preserving failure records and any `Retry-After` guidance. A rate limit is not evidence that a protein has no structure. New downloads are stored in the run's `structures/` directory with URL, model-version, and SHA-256 receipts. SHA-256 is a content checksum used to detect changes to a file.

Files lacking a matching receipt remain marked `cached_unknown_origin`. In verified AlphaFold files, the PDB B-factor field can store **pLDDT**, a per-residue local prediction-confidence score on a 0–100 scale. Conventional experimental PDB B-factors have a different meaning; an unverified field should not automatically be interpreted as pLDDT. Even verified pLDDT does not establish interaction-interface accuracy.

## Identity, sequence, and structure checks

The audit requires sequence columns and binary labels and checks accession filenames. It stops on conflicting sequences for one protein or shared proteins across splits. This protects the **protein-disjoint** evaluation design: each protein belongs to only one split. It does not independently rule out homology, meaning evolutionary relationships and sequence similarity between different proteins.

The registry retains original sequences, source CSV checksums, amino acid composition, and **endpoint counts**: how often each protein occurs in either column of the pair table. Endpoint counts describe participation in benchmark examples, not necessarily the number of experimentally established interaction partners. Pair references retain one-based data-row numbers, excluding the CSV header.

A protein is eligible only if it has:

- Between 1 and 1,500 standard amino acid residues.
- Exactly one structural model and one chain, with a sequence matching the supplied dataset sequence exactly.
- One unambiguous Cα (alpha-carbon) atom per residue and finite three-dimensional coordinates.
- Finite confidence-field values in the 0–100 range, with the provenance distinction described above.

Water is ignored; modified or unknown residues and alternative conformations are rejected. **Coverage** is a ratio of structure length to sequence length. Equal lengths do not prove that the residue identities match, so exact sequence equality is checked separately. No minimum confidence threshold is applied. Sequence checks precede structure checks, and each exclusion receives one primary reason.

Selection uses sorted accessions and a pseudorandom generator initialized with **seed 42**. A seed makes the selection reproducible for unchanged inputs. Sampling is **without replacement**, so each protein can be selected at most once, in train/validation/test order. When too few eligible proteins remain, all are retained and the shortfall is reported; the eligibility rules are not relaxed. The `embedding_row` field denotes a row within an output representation file and never replaces the UniProt identifier.

## Read the audit outputs

| Output | Question it answers |
| --- | --- |
| `registry.csv`, `pair_references.csv` | Which proteins and source pair rows contributed to the audit? |
| `eligibility.csv`, `exclusions.csv`, `download_failures.json` | Which proteins passed, and why were others excluded or unresolved? |
| `selected_registry.csv`, `sample_manifest.json` | Which protein identities and checksums define the frozen selection? |
| `preview_registry.csv`, `preview_summary.json` | What can be described while retrieval remains incomplete? These previews cannot feed representation generation. |
| `checkpoint1.md` | What population counts and limitations should be reviewed? |
| `distribution_summary.csv`, `composition_summary.csv` | What numerical summaries support the figures? |
| `audit_manifest.json`, `checksums.json` | Which inputs and recorded outputs define this audit? |

Figures include the population flow through filtering, exclusion reasons, length and participation distributions, and amino acid composition heatmaps. An **empirical cumulative distribution function (ECDF)** gives the fraction of observed proteins with a value at or below each horizontal-axis value. For sequence length, it helps compare the retained and excluded populations without choosing histogram bins. Empty populations have no curve.

Audits can be repeated before selection to retry downloads. Once proteins are selected, use a new run identifier for a new audit. Resuming a sample checks source CSVs, audit tables, pair references, eligible structure checksums, the audit manifest, seed/count settings, and the frozen sample checksum. This prevents a changed input from silently altering a supposedly matched comparison.

## Validation and later checkpoints

```bash
uv run python -m unittest discover -s tests -v
```

Tests use synthetic structures and pair tables to check identity handling, sequence conflicts, strict structure validation, missing inputs, reproducible sampling, split retention, shortfalls, and changed-source detection. Synthetic tests verify implementation behavior; they do not measure biological prediction accuracy or download structures.

The original milestone planned corrections to residue/token alignment, embedding pooling, and amino acid mapping before representation generation. Newer working-tree code includes related changes, but older cached representations may still have unknown provenance and must not be assumed corrected. A **token** is an input unit used by the protein language model; alignment must preserve the correspondence between each residue and its output vector.

Later matched-baseline stages still require rebuilt, provenance-verified representations and exact graphlet/orbit features using ORCA with a pinned version and license. In graph theory, a **graphlet** is a small induced subgraph; an **orbit** groups node positions that are equivalent under that graphlet's symmetries. These features differ from the whole-protein contact graphs informally called graphlets elsewhere in GMN. A small 10-protein-per-split **smoke benchmark**, an initial check that the workflow runs correctly, should precede full representation generation. The full executed notebook and explorer remain later-checkpoint goals. The earlier audit's lack of CUDA was an environment observation, not a permanent project requirement.

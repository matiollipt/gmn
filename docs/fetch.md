# Preparing the PPI benchmark for GMN

The biological input is a collection of protein pairs with interaction labels and amino acid sequences. The computational task is **binary classification**: learn to distinguish positive interaction examples (`Label = 1`) from negative examples (`Label = 0`). These are benchmark labels; a negative example does not establish that the proteins cannot interact in any biological context.

[PPIDataDownloader](../gmn/fetch.py) downloads the already curated Bernett et al. benchmark and prepares its records for GMN. It does not construct the original gold standard or repeat the authors' sequence-clustering procedures. See the [dataset provenance and verified counts](../README.md#dataset-provenance-and-local-preparation) for the published source and local audit.

## Why keep the original splits?

A **split** is a subset assigned to one stage of model development. Training examples determine the model's learned parameters. Validation examples support selection of model settings. Test examples are held out for evaluation of the selected procedure.

The source benchmark assigns proteins to disjoint splits: a protein in training should not appear in validation or test. This reduces **data leakage**, in which evaluation information influences fitting or model selection. It also makes the task more demanding than predicting new pairs composed of already-seen proteins. Distinct identifiers do not establish an absence of sequence similarity, so accession overlap and homology require separate consideration.

| Source prefix | GMN split | Intended role |
| --- | --- | --- |
| `Intra1` | `train` | Fit model parameters |
| `Intra0` | `val` | Compare models and settings |
| `Intra2` | `test` | Evaluate the selected procedure |

The positive and negative source files end in `_pos_rr.txt` and `_neg_rr.txt`. The benchmark is already redundancy-reduced upstream, meaning that highly similar sequences were limited according to the source procedure. GMN's additional local preparation concerns record compatibility and sequence availability.

## What local preparation changes

[load_split](../gmn/fetch.py) applies the following steps in order:

1. Read positive and negative pairs and assign their binary labels.
2. Remove **self-pairs**, in which both identifiers refer to the same protein. This defines the pair-prediction task used here; it is not a claim that homomeric interactions are biologically invalid.
3. Exclude pairs containing identifiers listed in the cached UniProt deleted Swiss-Prot accession file. An **accession** is a database identifier. This filter checks that list, not every aspect of current UniProt annotation or reviewed status.
4. Remove duplicate **unordered pairs** within each split: `(A, B)` and `(B, A)` represent the same pair. The current implementation keeps the first occurrence, including when labels disagree; it does not resolve contradictory biological evidence. The verified source snapshot contains no such duplicates.
5. Attach sequences from the supplied Swiss-Prot FASTA file by identifier and drop pairs missing either sequence. FASTA is a text format containing sequence identifiers and amino acid strings. The loader expects each FASTA record's identifier to match the accession in the pair table.

Missing sequences and deleted accessions can therefore reduce an already curated benchmark. Retaining the original split assignments does not guarantee unchanged class proportions or unchanged biological coverage.

## Run the standard pipeline

From the repository root:

```bash
uv run scripts/preprocess_dataset.py
```

The script uses [gmn.paths](../gmn/paths.py) to download original files into the raw-data directory, write sequence-enriched CSVs into the processed-data directory, and copy those CSVs into the interim-data directory. The processed files are the canonical training inputs. Structure validation and graph generation happen later; this step does not establish AlphaFold availability.

Each output row has the following schema:

| Column | Meaning |
| --- | --- |
| `InteractorA`, `InteractorB` | UniProt accessions identifying the pair's two proteins |
| `Label` | Positive (`1`) or negative (`0`) benchmark class |
| `SequenceA`, `SequenceB` | Amino acid sequences matched to those accessions |

## Use the downloader from Python

Run the following in the project environment, for example in a notebook using the GMN kernel:

```python
from gmn.fetch import PPIDataDownloader
from gmn.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR

# Fetch article 21591618, version 3, including its supplied sequence FASTA.
source = PPIDataDownloader(outdir=RAW_DATA_DIR)
source.download_gsppi_dataset(article_id=21591618, version=3)

# Prepare one split using the default filters and sequence attachment.
train = source.load_split("Intra1", outdir=PROCESSED_DATA_DIR, tag="train")
```

The class accepts a custom raw-file directory, but sequence attachment defaults separately to the FASTA under the canonical raw-data directory. Changing `outdir` alone does not redirect every reference input. For the standard workflow, use the central path registry and preprocessing script above.

## Reproducibility and interpretation

**Provenance** records where data came from and which transformations produced an output. Preserve the Figshare version, source file checksums, deleted-accession list, sequence FASTA, and filtering counts when comparing runs. A **checksum** is a content-derived identifier used to detect file changes. It checks byte-level identity, not biological correctness.

The downloader streams files in chunks and skips filenames that already exist. It does not automatically verify file checksums or completeness, so an existing file is not proof of a successful download. HTTP download failures raise exceptions. The deleted-accession list is retrieved over HTTPS from an EBI endpoint, with a UniProt endpoint as fallback, and is reused when cached. Its contents can differ between runs made with different reference snapshots.

For evaluation, distinguish the original benchmark, locally prepared pairs, structure-eligible pairs, and any smaller training sample. Each stage answers a different coverage question. The [baseline audit](baseline.md) records identities and exclusion reasons before selecting proteins for matched representation comparisons.

# GraphletMolNet (GMN)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch_Geometric-2.3+-ee4c2c.svg)](https://pyg.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.0+-0194E2.svg)](https://mlflow.org/)

**GraphletMolNet (GMN)** predicts binary protein–protein interactions (PPI) using residue-contact graphs from AlphaFold structures and optional ProtBERT sequence embeddings. It includes a multi-backbone variational protein-pair model, a structure-only Siamese graphlet GCN, and a separate node-level link predictor.

Here, “graphlets” refers to whole-protein residue-contact graphs stored as PyTorch Geometric objects. In graph theory, a graphlet is a small induced subgraph, containing selected nodes and all edges between them; an orbit groups symmetry-equivalent node positions within it. Exact graphlet/orbit counting is a planned baseline component, not an implemented feature extractor.

## From proteins to interaction predictions

The biological question is whether two proteins interact. GMN treats this as **binary classification**: each example contains two protein identifiers and a dataset label, `1` for a positive interaction example or `0` for a negative example. A negative benchmark label does not establish that the proteins never interact under any biological condition.

The model combines two descriptions of each protein. A **residue-contact graph** represents its internal structure: amino acid residues are nodes, and edges connect spatially nearby residues. A **sequence embedding** is a vector of numbers computed from the amino acid sequence by ProtBERT, a protein language model trained to learn patterns in sequences. Embedding dimensions are learned numerical features, not individually identified biochemical properties. AlphaFold structures describe individual proteins here; they do not directly supply the interface between two interacting proteins.

A **graph neural network (GNN)** updates residue representations using information from neighboring residues, a process called **message passing**. An **encoder** then summarizes those representations into a protein vector. A shared, or **Siamese**, encoder applies the same learned transformation to both proteins so that their vectors can be compared. The model's **backbone** is the chosen message-passing architecture. Its final **multilayer perceptron (MLP)** is a feed-forward neural network that maps the pair representation to an interaction score.

During **training**, the model adjusts its numerical parameters to reduce a loss, a measure of disagreement with the labels and other training targets. The **validation** split supports model and hyperparameter selection; hyperparameters are settings such as the learning rate or layer width. The **test** split is reserved for evaluating the selected procedure on held-out examples. Protein-disjoint splits place each protein in only one split, reducing the opportunity to memorize protein identities. They do not alone eliminate similarity between homologous proteins or guarantee performance in another biological setting.

## Implemented architectures

### Cached neighborhood fingerprint model

The deterministic [fingerprint pipeline](docs/fingerprints.md) combines
residue-centered spatial neighborhoods at 8, 12 and 16 Å, matching full-sequence
ProtBERT embeddings, and whole-protein context. It first trains a structural GCN,
freezes it, and caches features before the trainable projection MLPs. A second
stage learns modality/scale gates and a symmetric interaction classifier. These
neighborhoods are spatial sets, not exact graphlet-isomorphism classes or binding
interfaces. Cache entries retain residue mappings and upstream provenance.

```bash
uv run scripts/train_fingerprint.py structural
uv run scripts/train_fingerprint.py cache --generate-embeddings --allow-download
uv run scripts/train_fingerprint.py fusion
```

Validation average precision selects checkpoints; classification thresholds also
use validation only. Matched ablations and two-stage repeats with seeds 42, 43 and
44 are available. The [guide](docs/fingerprints.md) documents configuration,
cache bounds, evaluation, explanations, and offline notebook verification.
The existing models and checkpoint readers remain available below.

### Variational protein-pair GNN

The variational training entrypoint, [train_variational_ppi.py](scripts/train_variational_ppi.py), uses [VariationalPPIPredictor](gmn/variational_ppi.py). Both proteins share an encoder; repeated proteins within a batch are encoded once.

**Graph inputs.** Each protein must have 1–1,500 standard amino acids and a local file in Protein Data Bank (PDB) format that passes the [structure validator](gmn/baseline.py): one model and chain, exact sequence correspondence, unambiguous Cα (alpha-carbon) atoms, and finite coordinates and confidence values. Nodes carry 20-dimensional amino acid one-hot features and sinusoidal sequence-position encodings (16 dimensions by default). Message-passing edges combine symmetric spatial contacts with consecutive sequence neighbors. Spatial edges use Cα distance strictly below 8 Å by default, or a configurable symmetric k-nearest-neighbor graph. One ångström (Å) is 0.1 nanometres. Edge attributes store Cα distances.

The shared two-layer backbone uses ReLU and dropout, followed by concatenated global sum and mean pooling:

**One-hot encoding** assigns one channel to each of the 20 standard amino acids; only the channel corresponding to the residue is set to one. Positional encodings add numerical information about a residue's sequence index. **ReLU** is a nonlinear transformation that replaces negative values with zero; **dropout** randomly suppresses some activations during training to discourage dependence on particular features. **Pooling** summarizes all residues into one protein representation: sum pooling adds residue vectors, while mean pooling averages them. Keeping both retains information about overall signal and protein size. A k-nearest-neighbor graph connects each residue to its nearest residues in three-dimensional space before making the connections symmetric.

The backbones differ in how they aggregate neighbors. GCN (graph convolutional network) uses normalized neighbor aggregation with distance weights here. GraphSAGE learns to combine a residue's own state with its neighbors' aggregated states. GATv2 (graph attention network v2) learns weights for messages using multiple attention heads. GINE extends a graph isomorphism network with edge features. These names describe computational rules: attention is not a validated measure of biological importance, and the GINE implementation does not establish that protein structures can be uniquely distinguished.

| CLI backbone | PyG implementation | Distance handling |
| --- | --- | --- |
| `gcn` | `GCNConv` | Edge weights `exp(-distance / 8)` |
| `sage` | `SAGEConv` (GraphSAGE) | Uses adjacency; ignores distance attributes |
| `gat` | `GATv2Conv`, four heads averaged | Distance / 8 as edge attributes |
| `gin` | `GINEConv` with an MLP | Distance / 8 as edge attributes |

**Sequence integration.** The CLI supports three embedding modes:

| `--embedding-mode` | Features supplied to the model |
| --- | --- |
| `none` | Amino acid one-hot features plus positional encodings |
| `per_protein` (default) | Projected mean-pooled ProtBERT embedding concatenated with pooled GNN features before the Gaussian heads |
| `per_residue` | Aligned ProtBERT residue embeddings concatenated with amino acid one-hot features before message passing |

[ProteinEmbedding](gmn/protein_embedding.py) excludes special tokens and padding from residue outputs and mean pooling. Missing embeddings are computed in length-aware batches; `--embedding-batch-size` and `--max-embedding-batch-tokens` limit padded GPU work in the variational CLI. `--device auto` prefers CUDA and warns on CPU fallback. Missing pretrained weights are downloaded only with `--allow-download`; otherwise the local model snapshot is required. Existing variational caches are checked for shape and finite values, but those checks do not establish their sequence/model provenance.

Special tokens mark sequence boundaries for the language model, and padding fills unused positions in a batch of sequences of different lengths. Excluding them ensures that the pooled protein representation averages amino acid residues. A projection is a learned transformation of a vector into the feature dimensions expected by the next model component.

**Protein bottleneck and pair prediction.** Linear heads produce one diagonal Gaussian per protein, parameterized by `mu` and `logvar`, with `sigma = exp(0.5 * logvar)`. Training samples `z`; a deterministic evaluation forward pass uses `mu`. The symmetric pair representation is `[z_A * z_B, abs(z_A - z_B), sigma_A + sigma_B]`, which an MLP maps to an interaction logit. The training CLI evaluates loss at `mu` and computes classification metrics from Monte Carlo mean probabilities.

This **variational bottleneck** represents each protein by a learned distribution over a compact, unobserved (**latent**) vector. `mu` is its mean, `logvar` its log variance, and `sigma` its standard deviation; “diagonal Gaussian” means that the approximate distribution has no covariance between latent dimensions. A **head** is an output layer that predicts one of these quantities. Element-wise products and absolute differences compare the two protein vectors without depending on their order. A **logit** is an unbounded classification score; the sigmoid transformation maps it into a value between zero and one, interpreted as the model's predicted interaction probability.

**Training objective.** The joint loss is interaction BCE plus weighted Gaussian KL divergence and reconstruction losses (residue-feature MSE and sampled spatial-contact BCE). Reconstruction is conditioned on the protein latent vector and sequence positions. Auxiliary losses average unique proteins rather than weighting them by their frequency in pairs.

**Binary cross-entropy (BCE)** penalizes predictions that disagree with binary labels. **Kullback–Leibler (KL) divergence** regularizes the learned protein distribution toward a standard normal reference distribution. **Mean squared error (MSE)** measures squared differences between reconstructed and input residue features. Reconstruction asks whether the compressed protein representation can recover residue features and within-protein contacts; it encourages information retention but does not prove preservation of a binding interface. Loss weights control the relative influence of these objectives.

**Uncertainty.** Monte Carlo latent sampling reports probability mean/spread and posterior sigma with dropout disabled. These measure latent variability; they are not calibrated epistemic uncertainty or evidence of out-of-distribution reliability.

**Monte Carlo** estimation repeats predictions using sampled latent vectors and summarizes the resulting values. The learned Gaussian is an approximate **posterior**, a distribution inferred from the protein inputs. Its width and the spread of predicted probabilities describe variability within this model. **Epistemic uncertainty** concerns uncertainty about the model itself; **calibration** asks whether predictions of, for example, 0.8 correspond to positive labels about 80% of the time in comparable data. Neither follows from a small latent spread. **Out-of-distribution** inputs differ from the population or feature patterns used for training.

### Siamese graphlet GCN approach

[GraphletEncoder and GraphletLinkPredictor](gmn/graphlet_model.py) use two `GCNConv` layers, ReLU, dropout, and global mean pooling. The shared encoder produces `h_A` and `h_B`; an MLP classifies `[h_A * h_B, abs(h_A - h_B)]` with binary cross-entropy. This is a separate structure-only model, not an obsolete version of the variational architecture. Its older entrypoints consume cached residue-contact graphs from [pdb_to_graph](gmn/pdb_utils.py) and do not fuse the separately generated ProtBERT embeddings.

### Node-level GCN link predictor

[GCNEncoder and LinkPredictor](gmn/models.py) form a separate single-graph stack: two GCN layers with batch normalization and a dot-product edge decoder. It predicts links between nodes in one graph, rather than classifying pairs of whole-protein graphs.

GCN means **graph convolutional network**, which aggregates transformed information from graph neighbors. Batch normalization rescales intermediate activations using batch statistics during training. A dot product measures compatibility between two node vectors by multiplying corresponding entries and summing them. The meaning of a predicted link depends on what the nodes represent in the supplied graph.

## Dataset provenance and local preparation

The input is the **already curated, redundancy-reduced** Bernett et al. gold-standard sequence-based PPI benchmark, not an unprocessed interaction collection:

- [Paper: Cracking the black box of deep sequence-based protein–protein interaction prediction (2024)](https://doi.org/10.1093/bib/bbae076).
- [Figshare dataset, article 21591618, version 3](https://doi.org/10.6084/m9.figshare.21591618.v3), licensed CC BY 4.0.
- The publisher describes protein-disjoint splits, KaHIP partitioning to minimize cross-split sequence similarity, and CD-HIT redundancy reduction at a reported 40% pairwise sequence-similarity threshold. GMN consumes these splits; it does not rerun those upstream procedures. The sequence-similarity claim has not been independently recomputed here.

**Redundancy reduction** limits representation by highly similar sequences. KaHIP partitions a similarity graph into groups, while CD-HIT clusters similar sequences; these are upstream measures to make evaluation less dependent on close sequence relatives. **Data leakage** occurs when information that should be reserved for evaluation influences model fitting or selection. Shared accessions, identical sequences, and homologous sequences are related but distinct checks.

[PPIDataDownloader](gmn/fetch.py) reads the supplied positive/negative `*_rr.txt` files, assigns binary labels, and applies additional local checks: remove self-loops, filter accessions listed in the cached UniProt deleted Swiss-Prot accession list, deduplicate unordered pairs within each split, attach supplied Swiss-Prot sequences, and drop pairs with missing sequences. Deleted-accession filtering is not a general check of current reviewed status. The split assignments remain unchanged.

### Verified local snapshot (2026-11-01)

The six local pair files and supplied FASTA match the MD5 checksums in the [Figshare v3 metadata](https://api.figshare.com/v2/articles/21591618/versions/3). Across the downloaded pair files, there are **zero self-loops, zero unordered duplicate pairs within splits (including across positive/negative files), and zero proteins shared between splits**. The processed CSVs also retain protein-disjoint splits.

| Split | Source prefix | Published/source pairs | Deleted-accession removals | Missing-sequence removals | Local processed pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | `Intra1` | 163,192 | 30 | 173 | 162,989 |
| Validation | `Intra0` | 59,260 | 65 | 0 | 59,195 |
| Test | `Intra2` | 52,048 | 17 | 0 | 52,031 |

The removal counts above replay the current filtering rules against the local deleted-accession list and FASTA and reproduce the processed totals. Duplicate and self-loop removal changes no rows in this snapshot. Historical preprocessing logs record different deleted-accession totals; filtering depends on the cached reference files, so those older logs should not be used as counts for this snapshot. The downloader itself skips existing files and does not automatically verify their checksums.

Structure availability, sequence length, strict PDB eligibility, and optional pair subsampling impose **further** selection for variational training. Those training cohorts are smaller than the processed benchmark and must be reported separately.

## Data flow

```text
Curated Figshare v3 positive/negative splits + Swiss-Prot FASTA
    │ scripts/preprocess_dataset.py: local filtering + sequence attachment
    ▼
Canonical data/processed/{train,val,test}.csv (+ data/interim copies)
    │ scripts/build_alphafold_db.py
    ├── AlphaFold PDBs + download provenance receipts
    ├── Legacy contact graphs (.pt) and *_filtered.csv
    └── Mean-pooled ProtBERT sequence embeddings

Canonical splits + local PDBs
    │ scripts/train_variational_ppi.py: validate PDBs, select pairs,
    │ rebuild spatial/sequence graphs, load/compute optional embeddings
    ▼
Shared GCN / GraphSAGE / GATv2 / GINE → protein Gaussians
    ├── Symmetric pair MLP → PPI logits
    ├── Residue-feature + spatial-contact reconstruction
    └── MLflow metrics + checkpoints + benchmark JSON
```

Variational training builds its own graphs from validated PDBs; the legacy graph cache lacks its required metadata. The independent [traceable baseline audit and sampling workflow](docs/baseline.md) provides a registry, provenance checks, exclusions, and frozen protein selection. Only its first checkpoint is implemented; the variational training CLI does not automatically consume that frozen selection.

## Getting started

Use Python 3.11+ and [uv](https://github.com/astral-sh/uv). CUDA is optional; ProtBERT inference and larger graph cohorts benefit from a GPU.

```bash
git clone https://github.com/matiollipt/gmn.git
cd gmn
uv sync
```

### 1. Download and prepare the benchmark

```bash
uv run scripts/preprocess_dataset.py
```

Original Figshare files are stored in `data/raw/`. The script writes sequence-enriched `train.csv`, `val.csv`, and `test.csv` to `data/processed/` and copies them to `data/interim/`. Canonical paths are defined in [gmn.paths](gmn/paths.py); old copies under `data/raw/` are not the canonical training inputs.

### 2. Fetch structures and build legacy artifacts

```bash
uv run scripts/build_alphafold_db.py
```

[download_alphafold](gmn/pdb_utils.py) reuses nonempty cached PDBs, then tries model versions **v6, v4, v5**, followed by the AlphaFold prediction API. Newly downloaded files receive URL/version/SHA-256 provenance receipts; older cached files may have unknown origin.

Outputs include:

- `data/processed/alphafold/{pid}.pdb` and download receipts.
- `data/processed/graphlets/{pid}.pt`: legacy contact graphs, retaining proteins with at most 1,500 graph nodes.
- `data/processed/{train,val,test}_filtered.csv`: pairs with retained legacy graphs.
- `data/processed/seq_embeddings/per_protein/{pid}.pt`: mean-pooled ProtBERT embeddings. The script requests embeddings for the original loaded splits, not just structure-eligible proteins; this can be expensive.

### 3. Train and evaluate

```bash
# Small structural benchmark without ProtBERT inference
uv run scripts/train_variational_ppi.py --backbone all --embedding-mode none --max-pairs 60 --epochs 5

# All four backbones with pooled ProtBERT integration (default embedding mode)
uv run scripts/train_variational_ppi.py --backbone all --embedding-mode per_protein --max-pairs 400 --epochs 5

# GINE with per-residue ProtBERT features
uv run scripts/train_variational_ppi.py --backbone gin --embedding-mode per_residue --max-pairs 60 --epochs 10

# Legacy Siamese GCN
uv run scripts/train_graphlet_model.py

# Inspect experiment tracking
uv run mlflow ui
```

The variational CLI requires local PDBs (use `--structure-dir` to override the default) and sequence-enriched canonical CSVs. `--max-pairs` caps pairs **per split** after filtering, using class-balanced sampling where available; `0` disables the cap. Optional `--spatial-mode knn --k 16` replaces radius-based spatial contacts. See `uv run scripts/train_variational_ppi.py --help` for all options.

Runs log loss components, balanced accuracy, ROC-AUC, and latent uncertainty summaries to the `variational_ppi` MLflow experiment. They write final-epoch checkpoints to `models/variational_ppi_{backbone}.pt` and a summary to `models/variational_ppi_benchmark.json`; reruns overwrite these filenames.

An **epoch** is one pass through the training examples; a **checkpoint** saves model parameters and associated metadata. **Balanced accuracy** averages the fraction of positive pairs correctly classified (sensitivity) and the fraction of negative pairs correctly classified (specificity), giving both classes equal weight. Here the decision threshold is 0.5. **ROC-AUC**, the area under the receiver operating characteristic curve, measures how well scores rank positive pairs above negative pairs across thresholds; 0.5 corresponds to chance ranking. Neither metric establishes probability calibration or confirms an interaction experimentally.

The existing benchmark JSON records only **60 pairs per split** and 346 unique proteins, using per-protein embeddings. These are small experimental results, not a full-dataset performance claim. Historical checkpoints lack exact cohort IDs and full preprocessing provenance, as explained in the [notebook guide](notebooks/README.md).

## Notebooks and validation

See the [notebook setup and execution guide](notebooks/README.md) for optional dependencies and local inputs:

- [Dataset EDA](notebooks/eda_gs_dataset.ipynb): split counts, class balance, overlap, sequence distributions, cache coverage, and structure examples.
- [Reproducible 10% cohort](notebooks/ppi_10pct_data.ipynb): stratified split sampling, local-input coverage, and a common quick-check cohort.
- [Siamese graphlet GCN](notebooks/graphlet_ppi_baseline.ipynb): inexpensive structure-only control with fixed-batch diagnosis and held-out evaluation.
- [Deterministic fingerprint](notebooks/fingerprint_ppi_baseline.ipynb): structure GCN, cached ProtBERT fusion, fixed-batch diagnostic, and held-out evaluation. The [compact fusion variant](notebooks/fingerprint_ppi_compact.ipynb) tests a smaller head on the same cached features.
- Variational backbones, each tested separately: [GCN](notebooks/variational_ppi_baseline.ipynb), [GraphSAGE](notebooks/variational_ppi_sage.ipynb), [GATv2](notebooks/variational_ppi_gat.ipynb), and [GINE](notebooks/variational_ppi_gin.ipynb).
- Separate structure/sequence residue projections with learned gates: [64 units](notebooks/variational_ppi_gated_64.ipynb) and [128 units](notebooks/variational_ppi_gated_128.ipynb).
- [Model experiment tracker](notebooks/ppi_model_tracker.ipynb): read-only cohort, selection, and metric summary from the separate runs.
- [Synthetic workflow audit](notebooks/synthetic_ppi_workflow_audit.ipynb): bounded offline checks with invented proteins and random vectors; scores are not biological results.
- [Explainability and diagnostics](notebooks/explainability_variational_ppi.ipynb): archived metrics, training curves, bounded diagnostic predictions, residue gradients, masking controls, and feature/topology sensitivity. Fixed-weight perturbations are sensitivity analyses, not retrained ablations or validated binding-site explanations.

Tests already cover baseline auditing/sampling, variational graphs and models, embedding integration, and notebook analysis helpers:

```bash
uv run python -m unittest discover -s tests -v
```

## Project map

| Location | Purpose |
| --- | --- |
| [gmn/paths.py](gmn/paths.py) | Canonical data, embedding, structure, model, and log paths |
| [gmn/fetch.py](gmn/fetch.py) | Figshare download and local split preparation |
| [gmn/pdb_utils.py](gmn/pdb_utils.py) | AlphaFold retrieval and legacy contact graphs |
| [gmn/protein_embedding.py](gmn/protein_embedding.py) | ProtBERT residue and pooled embeddings; cache loading |
| [gmn/datasets.py](gmn/datasets.py) | Dataset adapters and protein-pair collation |
| [gmn/variational_ppi.py](gmn/variational_ppi.py) | Four backbones, protein Gaussian bottleneck, reconstruction, pair classification |
| [gmn/graphlet_model.py](gmn/graphlet_model.py) | Legacy Siamese GCN |
| [gmn/models.py](gmn/models.py) | Single-graph node-link GCN with dot-product decoding |
| [gmn/baseline.py](gmn/baseline.py) | Traceable registry, strict structure audit, deterministic sampling |
| [scripts/](scripts/) | Preprocessing, structure preparation, and training entrypoints |
| [notebooks/](notebooks/) | EDA, training, and diagnostic notebooks |
| [tests/](tests/) | Automated validation |
| [AGENTS.md](AGENTS.md) | Agent working conventions and maintenance notes |

## Development status

The committed baseline milestone (`e02c2dc`, 2026-10-13) introduced the traceable audit and sampling checkpoint. This README also documents the newer variational and notebook implementations present in the working tree, checked against the code, agent-session checkpoint snapshots, [runtime logs](logs/g_ppin.log), and [notebook notes](notebooks/README.md). Their presence does not imply that later matched-representation baseline checkpoints are complete.

Remaining work includes exact graphlet/orbit features and subsequent matched-baseline stages, stronger embedding/cohort provenance, unified configuration, and automated CI. Legacy maintenance issues remain in [build_local_alphafold.py](scripts/build_local_alphafold.py) (missing `AlphaFoldDownloader`), [train_graphlet_gpu.py](scripts/train_graphlet_gpu.py) (nonexistent path module), and [training_helpers.py](gmn/training_helpers.py) (unimported symbols).

# Project: GMN (Graphlet Matching Network / GraphletMolNet)

## Domain Context
Bioinformatics / Protein-Protein Interaction (PPI) Prediction using structural topology and sequence embeddings.

## Project Goal
Predict interactions (binary classification link prediction) between pairs of proteins based on structural topology derived from AlphaFold 3D structures (represented as PyTorch Geometric residue-contact graphs / "graphlets") and sequence representations.

## Architecture Overview
The system implements a Siamese Graph Neural Network (GNN) for PPI prediction:
1. **Graphlet Encoder (`GraphletEncoder`)**: A 2-layer Graph Convolutional Network (`GCNConv`) with ReLU activations, dropout, and global mean pooling to convert protein residue interaction networks ($C_\alpha$ contacts $< 8.0\text{ \AA}$ with 20-dim one-hot amino acid features) into protein-level topological embeddings.
2. **Siamese Link Predictor (`GraphletLinkPredictor`)**: Encodes interactor pairs ($g_A, g_B$), constructs joint pair representations using element-wise multiplication and absolute difference ($[h_A \odot h_B, |h_A - h_B|]$), and classifies interaction probability using a Multi-Layer Perceptron (MLP) with binary cross-entropy loss.
3. **Alternative Link Predictor (`models.py`)**: Single-graph GCN link predictor using dot-product decoding for node-link prediction tasks (`GCNEncoder`, `LinkPredictor`).

## Data Pipeline & Flow
1. **Gold Standard Dataset Ingestion**: `scripts/preprocess_dataset.py` uses `PPIDataDownloader` (`gmn/fetch.py`) to download the Bernett et al. 2024 gold-standard PPI dataset from Figshare (Article ID `21591618`, v3).
   - Cleans splits (`Intra1` -> `train.csv`, `Intra0` -> `val.csv`, `Intra2` -> `test.csv`).
   - Drops obsolete UniProt/SwissProt accessions (fetched via FTP `delac_sp.txt`), duplicate pairs (order-invariant), self-loops, and attaches SwissProt sequence data.
2. **AlphaFold Structure & Graphlet Generation**: `scripts/build_alphafold_db.py` fetches AlphaFold PDB files (`AF-{pid}-F1-model_v4.pdb` via `gmn/pdb_utils.py`), extracts $C_\alpha$ coordinates, computes distance matrices, constructs PyG contact graphs (`.pt` files in `data/processed/graphlets/`), filters out proteins exceeding max length (1500 residues), and computes ProtBERT embeddings (`ProteinEmbedding` in `gmn/protein_embedding.py`).
3. **Training & Experiment Tracking**: `scripts/train_graphlet_model.py` / `scripts/train_graphlet_gpu.py` load pair graphlets using `GraphletPairDataset` and `collate_graphlet_pairs` (`gmn/datasets.py`), train `GraphletLinkPredictor`, and log parameters, loss, balanced accuracy, and ROC-AUC metrics to MLflow (`graphlet_model` experiment).

## Key Modules & Files
- `gmn/paths.py`: Central path registry (`DATA_DIR`, `RAW_DATA_DIR`, `INTERIM_DATA_DIR`, `PROCESSED_DATA_DIR`, `GRAPHLET_DIR`, `ALPHAFOLD_DIR`, `MODELS_DIR`, `LOG_DIR`, `train.csv`, `val.csv`, `test.csv`).
- `gmn/logger_setup.py`: Project logger writing to `logs/g_ppin.log` and `sys.stdout`.
- `gmn/fetch.py`: `PPIDataDownloader` for Figshare PPI dataset download and SwissProt accession cleaning.
- `gmn/pdb_utils.py`: `download_alphafold` structure retrieval and `pdb_to_graph` graphlet construction.
- `gmn/protein_embedding.py`: `ProteinEmbedding` wrapper around `Rostlab/prot_bert` for per-protein and per-residue embeddings.
- `gmn/datasets.py`: `GraphDataset`, `GraphletLoader`, `GraphletPairDataset`, and `collate_graphlet_pairs` collator function.
- `gmn/graphlet_model.py`: `GraphletEncoder`, `GraphletLinkPredictor`, `train_epoch()`, and `evaluate()`.
- `gmn/variational_ppi.py`: Multi-backbone (`gcn`, `sage`, `gat`, `gin`) spatial/sequence GNN with a protein-level Gaussian variational bottleneck (`VariationalPPIPredictor`, `GNNBackbone`, `build_protein_graph`, `protein_graph_from_pdb`, `ProteinPairDataset`, `joint_loss`).
- `gmn/baseline.py`: Traceable registry, structure eligibility audit, and deterministic sampling checkpoint.
- `gmn/models.py`: Alternate GCN node/link prediction stack (`GCNEncoder`, `LinkPredictor`).
- `gmn/training_helpers.py`: Legacy training helper stubs.
- `scripts/preprocess_dataset.py`: CLI script for dataset downloading and split preprocessing.
- `scripts/build_alphafold_db.py`: Pipeline entrypoint for downloading PDBs into `ALPHAFOLD_DIR`, generating graphlets, filtering long sequences, and generating sequence embeddings.
- `scripts/build_local_alphafold.py`: Legacy/unmaintained script (contains broken import `AlphaFoldDownloader`).
- `scripts/train_variational_ppi.py`: CLI entrypoint for training and benchmarking all four Variational PPI GNN backbones (`gcn`, `sage`, `gat`, `gin`) with MLflow logging and uncertainty estimation.
- `scripts/train_graphlet_model.py`: Legacy MLflow-integrated PyTorch GNN training entrypoint.
- `scripts/train_graphlet_gpu.py`: GPU training script variant using filtered dataset splits (`train_filtered.csv`).
- `notebooks/variational_ppi_baseline.ipynb`: End-to-end documented notebook loading splits, constructing protein graphs from `ALPHAFOLD_DIR`, training all four backbones, and running predictions with MC latent uncertainty.

## Agent Working Rules & Guidelines
- **Explanatory writing**: Write README, documentation, and notebook Markdown for bioinformaticians with mixed levels of ML experience. Introduce the biological question before the computational method, define technical terms and acronyms at first use in each independently readable document, and explain how each method represents proteins or supports PPI evaluation.
- **Terminology and evidence**: Use precise ML and statistical terms with biological context (for example, an embedding is a numerical representation of a sequence, not a measured biochemical property). Explain equations, units, tensor dimensions, metrics, and figure interpretation where they appear. Distinguish dataset labels from biological truth, residue contacts from intermolecular interfaces, model sensitivity from causal evidence, and latent sampling spread from calibrated predictive uncertainty. Preserve useful technical detail without assuming specialist ML knowledge.
- **Package & Environment Management**: Always execute commands using `uv run` (e.g., `uv run scripts/preprocess_dataset.py`).
- **Path Registry**: Always import path constants from `gmn.paths` to maintain consistency across the pipeline. Do NOT import non-existent modules like `gmn.paths_extended`.
- **Data Schema**: PPI interaction dataframes expect columns `InteractorA`, `InteractorB`, and `Label` (0 or 1), with optional `SequenceA` and `SequenceB`.
- **Known Issues / Maintenance Touchpoints**:
  - `scripts/build_local_alphafold.py` references `AlphaFoldDownloader` which is not present in `gmn/fetch.py`.
  - `scripts/train_graphlet_gpu.py` imports `gmn.paths_extended` instead of `gmn.paths`.
  - `gmn/training_helpers.py` contains unimported symbols (`LinkPredictor`, `balanced_accuracy_score`, `roc_auc_score`).

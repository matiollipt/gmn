# Project: GMN (Graphlet Matching Network)

## Domain Context

Bioinformatics / Protein-Protein Interaction (PPI) Prediction.

## Project Goal

Predict interactions (links) between pairs of proteins based on their structural topology. The project uses "graphlets" (small subgraph patterns) derived from protein structures (e.g., from AlphaFold) as the primary representation.

## Architecture Overview

The system implements a Siamese-style Graph Neural Network (GNN):

1. **Graphlet Encoder**: A GCN (Graph Convolutional Network) that processes graphlet-based graphs for each protein.
2. **Link Predictor**: Takes the encoded representations of two proteins and classifies their interaction likelihood using a Multi-Layer Perceptron (MLP).

## Key Modules

- `gmn/graphlet_model.py`: Core GNN logic (`GraphletEncoder`, `GraphletLinkPredictor`).
- `gmn/datasets.py`: Data loading logic for interaction triples and graphlet pairs.
- `gmn/paths.py`: Central registry for data and model directories.
- `gmn/training_helpers.py`: Logic for training loops and evaluation metrics.
- `scripts/`: Entrypoints for preprocessing (`preprocess_dataset.py`) and training (`train_graphlet_model.py`).

## Data Flow

1. **Raw CSV**: Protein interactor pairs and labels.
2. **AlphaFold Structure**: Structural data fetched/built.
3. **Graphlet Processing**: Structures converted to graphlet graphs (stored as `.pt` files in `data/processed/graphlets`).
4. **Training**: Model consumes graphlet pairs and labels to optimize binary cross-entropy.

## Interaction for Agents

- **Paths**: Always import from `gmn.paths` to maintain consistency.
- **Model Training**: Use `train_graphlet_model.py` for standard training; use `train_graphlet_gpu.py` for GPU-accelerated runs.
- **Data Schema**: Interactor columns are typically `InteractorA` and `InteractorB` with a `Label` column (0 or 1).

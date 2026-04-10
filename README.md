# GraphletMolNet (GMN)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

**GraphletMolNet** is a structural bioinformatics project designed for predicting Protein-Protein Interactions (PPI) using graphlet-based topological representations and Graph Neural Networks (GNN).

## Overview

The core idea of GMN is to represent proteins not just by their sequences, but by the local structural topology of their residue interaction networks. By encoding these "graphlets" using a Graph Convolutional Network (GCN), the model can learn complex interaction patterns that are often missed by sequence-only methods.

## Getting Started

### Prerequisites

- [uv](https://github.com/astral-sh/uv) (Recommended) or `pip`
- Python 3.11+

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd gmn

# Setup environment and install dependencies
uv sync
```

### Data Preparation

The pipeline expects protein interactor pairs in CSV format.

1.  **Preprocess Dataset**: Prepare the CSV splits.
    ```bash
    uv run scripts/preprocess_dataset.py
    ```
2.  **Fetch Structures**: Download AlphaFold structures for the proteins.
    ```bash
    uv run scripts/build_alphafold_db.py
    ```
3.  **Generate Graphlets**: (Ensure graphlet generation logic is executed if not automated).

## Usage

To train the baseline Graphlet-based model:

```bash
uv run scripts/train_graphlet_model.py
```

For GPU-accelerated training:

```bash
uv run scripts/train_graphlet_gpu.py
```

## Project Structure

```text
gmn/
├── AGENTS.md            ← Context for AI agents
├── pyproject.toml       ← uv/Build configuration
├── gmn/                 ← Core library
│   ├── graphlet_model.py ← GNN architectures
│   ├── datasets.py       ← Data loading & collators
│   └── paths.py          ← Path registry
├── scripts/             ← Entrypoints for processing & training
├── data/                ← Data storage (Raw/Interim/Processed)
└── notebooks/           ← Exploration & EDA
```

## Internal Production Road Map (Quick Stats)

- [ ] **Unified Configuration**: Adopt YAML-based hyperparameter management.
- [ ] **Unit Testing**: Implement test suite for GNN layers and data transformations.
- [ ] **CI/CD**: Add GitHub Actions for automated linting and testing.
- [ ] **Refactoring**: Clean up redundant training loops in `scripts/`.

---

> [!NOTE]
> For a detailed technical analysis and a full roadmap, see the [Production Readiness Report](file:///home/clever/.gemini/antigravity/brain/4bd2eb1a-661f-452e-a69e-5e89b06aa933/production_readiness_report.md).

> [!TIP]
> Use `uv run` to ensure scripts are executed within the managed environment.

# PPI data and model training map

The diagram below follows the training pipeline. The final combination is a proposed experiment.

## Shared input and evaluation path

The curated protein–protein interaction (PPI) splits supply `InteractorA`, `InteractorB`, `Label`, and protein sequences. [The cohort notebook](../notebooks/ppi_10pct_data.ipynb) preserves the original train, validation, and test roles while taking a deterministic, label-stratified 10% sample. `common_cached` retains pairs for which both proteins have local AlphaFold structures and both sequence-embedding modes. The 64-pair cohort checks whether the code and optimizer can learn; it is too small to establish a winning model.

AlphaFold PDB files provide each protein's Cα coordinates. Edges join residues **within one protein** when their Cα atoms are less than 8 Å apart; these are not measured contacts between the two proteins. ProtBERT supplies either one numerical vector per protein or a vector per residue. The latter has 1,024 channels and is cached so model comparisons do not need to recompute the language model.

```mermaid
flowchart LR
    L[Curated pair labels and sequences] --> S[Fixed train / validation / test cohorts]
    P[AlphaFold PDBs] --> G[Residue contact graphs]
    E[Cached ProtBERT vectors] --> V[Protein-level or residue-level features]
    G --> A[Structure-only Siamese GCN]
    G --> B[Variational GCN / SAGE / GATv2 / GINE]
    G --> C[Gated residue GCN]
    G --> D[Deterministic fingerprint]
    V --> B
    V --> C
    V --> D
    S --> T[Separate training runs]
    A --> T
    B --> T
    C --> T
    D --> T
    T --> Q[Select by validation ROC-AUC]
    Q --> H[One held-out test evaluation]
    H --> R[Read-only model tracker]
```

## What is trained, where, and why

| Approach | Protein input → pair prediction | Training objective | Question it tests | Run location |
| --- | --- | --- | --- | --- |
| Siamese graphlet GCN | 20-channel amino-acid graph → shared two-layer GCN → mean-pooled protein vectors → multiplication and absolute-difference pair head | Pair-label binary cross-entropy (BCE) | How far can structure alone go with a small model? | [Graphlet notebook](../notebooks/graphlet_ppi_baseline.ipynb); [model](../gmn/graphlet_model.py) |
| Variational GNN backbones | Residue identity, position, contacts, and one ProtBERT vector per protein → GCN, GraphSAGE, GATv2, or GINE → Gaussian protein vector → symmetric pair head | Pair BCE + weighted Kullback–Leibler (KL) regularization + residue/contact reconstruction | Which message-passing rule improves structure-plus-sequence prediction? | Separate [GCN](../notebooks/variational_ppi_baseline.ipynb), [SAGE](../notebooks/variational_ppi_sage.ipynb), [GATv2](../notebooks/variational_ppi_gat.ipynb), and [GINE](../notebooks/variational_ppi_gin.ipynb) notebooks; [model](../gmn/variational_ppi.py) |
| Gated residue GCN | Structural channels and per-residue ProtBERT channels → separate projections → learned per-channel gate → GCN → Gaussian protein vector → pair head | Same variational joint loss | Does residue-level sequence information help, and does 128-unit width justify its cost over 64? | Separate [64-unit](../notebooks/variational_ppi_gated_64.ipynb) and [128-unit](../notebooks/variational_ppi_gated_128.ipynb) notebooks; [model](../gmn/variational_ppi.py) |
| Deterministic fingerprint | Stage 1 graph GCN → frozen residue descriptors at 8, 12, and 16 Å scales → structure/sequence/context projections and gates → symmetric pair head | BCE for the structural stage and BCE for the fusion stage | Do reusable multiscale descriptors add predictive value beyond simpler encoders? | [Standard](../notebooks/fingerprint_ppi_baseline.ipynb) and [compact](../notebooks/fingerprint_ppi_compact.ipynb) fusion notebooks; [model](../gmn/fingerprint.py) |

Each notebook trains on its own training split, selects a checkpoint using **validation ROC-AUC**, and evaluates the held-out test split after selection. It reports source and usable pair counts, loss, and metrics. Quick-run checkpoints and manifests go under `notebooks/outputs/ppi_experiments/`; the [tracker](../notebooks/ppi_model_tracker.ipynb) reads them without fitting a model. Training chooses CUDA when available; an explicit CUDA request fails if no GPU is present.

## How to combine the approaches

First compare the models on the *same eligible pairs*, split, seed, training budget, and selection rule. The current models have different input requirements, so an apparent gain can otherwise come from a changed cohort. The graphlet GCN is the low-cost control. GraphSAGE and the normalized GCN are the first candidates for the larger matched run; then compare standard versus compact fingerprint fusion and the gated residue GCN.

If complementary models remain useful on a sufficiently large matched cohort, train a **separate late-fusion model** on out-of-fold predictions produced from training-only folds. Choose its design and checkpoint with validation data, then evaluate it once on test data. Do not fit that combiner on the same validation or test labels used to report its performance. This keeps the distinct protein encoders auditable while testing whether their predictions add information.

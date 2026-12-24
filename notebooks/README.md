# GMN PPI experiments

For the input-to-model paths and the role of each training objective, see the [PPI data and training map](../docs/ppi_training_flow.md) and its diagram.

The curated protein–protein interaction (PPI) labels define the prediction task. A negative label is a benchmark example, not proof that two proteins never interact. AlphaFold residue contacts describe geometry **within** a protein; they do not identify a binding interface between proteins. A sequence embedding is a learned numerical representation.

Start with [the 10% cohort audit](ppi_10pct_data.ipynb). It deterministically samples each canonical split in `gmn.paths` by label and unordered pair identity. The saved cohort has 16,299 training, 5,921 validation, and 5,204 test pairs. The `common_cached` subset has 806/613/634 pairs with local structures and both embedding modes. Its `quick_64` subset has 64 pairs per split; `dual_stream_quick_16` bounds memory for per-residue feature experiments. Quick runs check plumbing and optimizer behavior; compare models on `common_cached` with matched data, seed, budget, and selection rules.

| Approach | Notebook | Input and model | Training objective |
| --- | --- | --- | --- |
| Siamese graphlet GCN | [Graphlet](graphlet_ppi_baseline.ipynb) | 20-channel amino-acid residue graph → two-layer GCN → symmetric pair head | Pair BCE; validation ROC-AUC selects checkpoint |
| Deterministic fingerprint | [Fingerprint](fingerprint_ppi_baseline.ipynb) | Residue graph GCN, frozen per-residue ProtBERT, cached multiscale neighborhoods, symmetric fusion head | Pair binary cross-entropy (BCE); validation ROC-AUC selects checkpoint in this comparison |
| Compact fingerprint fusion | [Compact fingerprint](fingerprint_ppi_compact.ipynb) | Same selected structural encoder and cached features; 128-unit hidden layer and 64-channel descriptor projection | Same BCE and selection rule; matched capacity comparison |
| Variational GCN | [GCN](variational_ppi_baseline.ipynb) | Residue graph + per-protein ProtBERT → GCN → Gaussian protein latent → pair head | Pair BCE + weighted KL and reconstruction; validation ROC-AUC selects checkpoint |
| Variational GraphSAGE | [GraphSAGE](variational_ppi_sage.ipynb) | Same inputs and latent head; GraphSAGE message passing | Same variational objective |
| Variational GATv2 | [GATv2](variational_ppi_gat.ipynb) | Same inputs and latent head; attention message passing | Same variational objective |
| Variational GINE | [GINE](variational_ppi_gin.ipynb) | Same inputs and latent head; edge-aware GIN message passing | Same variational objective |
| Gated residue GCN, 64 units | [Gated 64](variational_ppi_gated_64.ipynb) | Separate structural and 1,024-channel sequence projections per residue, learned channel gate, GCN | Same variational objective; validation ROC-AUC selects checkpoint |
| Gated residue GCN, 128 units | [Gated 128](variational_ppi_gated_128.ipynb) | Same dual-stream architecture with twice the projection width | Same objective and cohort for a capacity comparison |

Each notebook reports source and usable pair counts, a fixed-mini-batch overfit diagnostic, training components, validation selection, and one held-out test evaluation. Outputs are isolated under `notebooks/outputs/ppi_experiments/`. Set `RUN_MODE="ten_percent"` for the **locally cached portion** of the 10% source sample, shared by all architectures; the full 10% CSVs remain available for future embedding generation. Fingerprint fusion and gated residue models use per-residue ProtBERT vectors; the original variational backbones use per-protein vectors. Compare only after checking each notebook's attrition table.

The [model tracker](ppi_model_tracker.ipynb) reads saved results from these separate runs and displays cohort size, checkpoint selection, and metrics in one place. It performs no training and never uses test scores to select a model.

**Optimization priority.** (1) Resolve data and optimizer failures with fixed-batch checks; retain the 13,825-parameter graphlet GCN as the inexpensive control. (2) Compare the normalized variational GCN and GraphSAGE on `common_cached`: GraphSAGE had the strongest quick validation ROC-AUC (0.660) with 107,797 parameters, but its 64-pair test ROC-AUC was 0.502, so it is only a candidate. (3) Compare standard and compact deterministic fingerprint fusion on the same cached features; test whether residue-level sequence detail justifies roughly half a million to one million parameters. (4) Test the 64-unit gated residue model against these controls, increasing to 128 only if matched validation gains justify its cost. (5) Compare GATv2 and GINE with the same cohort and budget. `gmn.models.LinkPredictor` is a different node-link task and is not directly comparable to pair-of-protein classification.

The archived four-backbone result in `models/variational_ppi_benchmark.json` used only 60 pairs per split. Validation ROC-AUC ranged from 0.38 to 0.52 and BCE was unstable, so it does not establish a winning architecture. The residue-sum pooling scale was a plausible source of large logits; new variational notebooks opt into pooled-feature normalization and gradient clipping while old checkpoint behavior remains available. Existing saved graphlets were found with **all-zero amino-acid features**; the graphlet notebook rebuilds invalid records from local PDBs into an isolated cache, and the dataset loader now rejects invalid graphlets. BCE near 0.693 for a few first-epoch batches alone does not establish failure. If a fixed-batch diagnostic cannot reduce BCE, inspect labels, logits, gradients, and graph features before tuning architecture.

In the shared 64-pair smoke test, the gated 64-unit model used 176,405 trainable parameters and reached validation ROC-AUC 0.595; 128 units used 390,613 parameters and reached 0.566. Both overfit a fixed training batch, so the larger model has no demonstrated advantage yet. The separate 16-pair check agreed on direction but was even noisier. These small validation sets cannot support an architecture winner; repeat on `common_cached` before increasing capacity.

The standard fingerprint fusion head has 1,121,165 trainable parameters. The compact variant has 503,245 and reuses the same structural encoder and cache. On the shared 64-pair validation split, ROC-AUC was 0.517 for standard fusion and 0.507 for compact fusion. This small difference gives no evidence that the larger head is worth its parameter cost. Both reduced training BCE across three epochs while validation discrimination stayed near chance; repeat the comparison on `common_cached` before selecting either head.

The [synthetic workflow audit](synthetic_ppi_workflow_audit.ipynb) exercises software behavior without biological data. The [dataset EDA](eda_gs_dataset.ipynb) examines source composition; the [explainability notebook](explainability_variational_ppi.ipynb) analyzes saved predictions and input sensitivity. Synthetic scores and input sensitivity are not evidence of biological predictive performance or binding interfaces.

Run from the project root with the project environment:

```bash
# Write the reproducible 10% cohort and its manifest.
uv run scripts/sample_ppi_splits.py
# Start Jupyter with the notebook dependency group.
uv run --group notebooks jupyter lab
```

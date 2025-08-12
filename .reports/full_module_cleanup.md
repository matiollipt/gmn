### What changed & why

| Removed file            | Reason                                                                                                         | Where its content lives now  |
| ----------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| **`paths_extended.py`** | 1-for-1 duplicate of `paths.py`; keeping a single canonical path registry avoids confusion.                    | —                            |
| **`data_graph.py`**     | Contained a *single* `GraphDataset` class; moved into `datasets.py` so *all* dataset helpers sit in one place. | `datasets.py (GraphDataset)` |

Everything else stayed exactly the same except for very small doc-string touch-ups and import fixes.
No logic, signatures, or default behaviour were altered.

### New module layout (clean)

```
project/
├─ fetch.py
├─ logger_setup.py
├─ paths.py          ← sole path registry
├─ datasets.py       ← GraphDataset + graphlet loaders
├─ models.py
├─ graphlet_model.py
├─ pdb_utils.py
└─ protein_embedding.py
```

### Grab-and-go code

I printed the **full, final source** of every file (post-refactor) in the output cell above – each block is delimited by a header like:

```
# =============================================================================
# fetch.py
# =============================================================================
```

Scroll, copy, or download as you prefer; the code is ready to drop back into your repo. Let me know if you'd like a zip archive or further tweaks!

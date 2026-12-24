# ==============================================================================
# paths.py
# ==============================================================================

"""Lightweight project-wide path registry (consolidated)."""

from pathlib import Path

# ────────────────────────────────────────────────
# Directories
# ────────────────────────────────────────────────
PROJ_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMB_PER_PROTEIN_DIR = PROCESSED_DATA_DIR / "seq_embeddings" / "per_protein"
EMB_PER_RESIDUE_DIR = PROCESSED_DATA_DIR / "seq_embeddings" / "per_residue"
GRAPHLET_DIR = PROCESSED_DATA_DIR / "graphlets"
ALPHAFOLD_DIR = PROCESSED_DATA_DIR / "alphafold"
BASELINE_DIR = PROCESSED_DATA_DIR / "baseline_v1"
FINGERPRINT_CACHE_DIR = PROCESSED_DATA_DIR / "fingerprints_v1"
MODELS_DIR = PROJ_ROOT / "models"
FINGERPRINT_RUN_DIR = MODELS_DIR / "fingerprints_v1"
LOG_DIR = PROJ_ROOT / "logs"

# ────────────────────────────────────────────────
# Canonical CSV splits
# ────────────────────────────────────────────────
TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
VAL_FILE = PROCESSED_DATA_DIR / "val.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test.csv"

TRAIN_FILTERED_FILE = PROCESSED_DATA_DIR / "train_filtered.csv"
VAL_FILTERED_FILE = PROCESSED_DATA_DIR / "val_filtered.csv"
TEST_FILTERED_FILE = PROCESSED_DATA_DIR / "test_filtered.csv"

# Ensure folders exist
for _d in (
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    EMB_PER_PROTEIN_DIR,
    EMB_PER_RESIDUE_DIR,
    GRAPHLET_DIR,
    ALPHAFOLD_DIR,
    MODELS_DIR,
    LOG_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

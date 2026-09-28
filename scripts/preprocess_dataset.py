# preprocess_dataset.py
# Preprocess the Bernett et al. 2024 gold-standard PPI dataset.
from gmn.logger_setup import get_logger
from gmn.fetch import PPIDataDownloader
from gmn.paths import RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR

log = get_logger()


def main():
    """
    Download the gold-standard PPI splits from Figshare, and clean the resulting data by
    removing obsolete accessions, duplicate interactions, and self-loops.

    Writes the preprocessed data to files named `train.csv`, `val.csv`, and `test.csv` in
    `PROCESSED_DATA_DIR` and `INTERIM_DATA_DIR`.

    :return: None
    """
    dd = PPIDataDownloader()
    log.info("Downloading gold-standard PPI splits")
    dd.download_gsppi_dataset()
    log.info("Cleaning splits")
    for prefix, tag in [("Intra1", "train"), ("Intra0", "val"), ("Intra2", "test")]:
        log.info(f"→ {prefix}: {tag}")
        df = dd.load_split(prefix, outdir=PROCESSED_DATA_DIR, tag=tag)
        df.to_csv(INTERIM_DATA_DIR / f"{tag}.csv", index=False)
    log.info("Done Cleaning splits")

if __name__ == "__main__":
    main()


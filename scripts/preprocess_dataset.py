# preprocess_dataset.py
# Preprocess the Bernett et al. 2024 gold-standard PPI dataset.
from gmn.logger_setup import get_logger
from gmn.fetch import PPIDataDownloader
from gmn.paths import RAW_DATA_DIR

log = get_logger()


def main():
    dd = PPIDataDownloader()
    log.info("Downloading gold-standard PPI splits")
    dd.download_gsppi_dataset()
    log.info("Cleaning splits")
    for prefix, tag in [("Intra1", "train"), ("Intra0", "val"), ("Intra2", "test")]:
        log.info(f"→ {prefix}: {tag}")
        dd.load_split(prefix, outdir=RAW_DATA_DIR, tag=tag)
    log.info("Done Cleaning splits")

if __name__ == "__main__":
    main()

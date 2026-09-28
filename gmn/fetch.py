# ==============================================================================
# fetch.py
# ==============================================================================

"""Gold-standard PPI downloader & pre-processor."""

import re
import requests
from pathlib import Path
import pandas as pd
from Bio import SeqIO
from collections import defaultdict

from .paths import RAW_DATA_DIR
from .logger_setup import get_logger

log = get_logger()


class PPIDataDownloader:
    """
    Download the Gold Standard Dataset (GS Dataset) for sequence-based PPI prediction from the paper:

    Judith Bernett, David B Blumenthal, Markus List, Cracking the black box of deep sequence-based protein–protein interaction prediction, Briefings in Bioinformatics, Volume 25, Issue 2, March 2024, bbae076, https://doi.org/10.1093/bib/bbae076

    * The dataset contains:
    - 163,192 training points (Intra-1)
    - 59,260 validation points (Intra-0)
    - 52,048 test points (Intra-2))
    - Corresponding protein sequences from Swissprot

    * Dataset Characteristics:
    - No direct data leakage: proteins from training are not contained in validation or test, proteins from validation are not in training or test, proteins from test are not in validation or training
    - Minimized sequence similarity between training, validation, test because whole human proteome was split with KaHIP such that sequence similarities are minimized w.r.t. length-normalized bitscores
    - Redundancy-reduction with CD-HIT: inside of the datasets, no proteins with >40% pairwise sequence similarity
    """

    BASE_URL = "https://api.figshare.com/v2"

    def __init__(self, outdir: Path = RAW_DATA_DIR):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.data = defaultdict(dict)

    # --------------------------------------------------
    # 1. Figshare download
    # --------------------------------------------------
    def download_gsppi_dataset(
        self, article_id: int = 21591618, version: int = 3
    ) -> None:
        """
        Download the Gold Standard Dataset (GS Dataset) for sequence-based PPI prediction
        from Figshare.

        Parameters
        ----------
        article_id : int, optional
            Figshare article ID, by default 21591618
        version : int, optional
            Figshare article version, by default 3

        """
        meta = requests.get(
            f"{self.BASE_URL}/articles/{article_id}/versions/{version}"
        ).json()
        for f in meta["files"]:
            fp = self.outdir / f["name"]
            if fp.exists():
                log.info(f"{fp.name} already present – skip")
                continue
            log.info(f"→ Download {fp.name}")
            r = requests.get(f["download_url"], stream=True)
            r.raise_for_status()
            with open(fp, "wb") as w:
                for chunk in r.iter_content(8192):
                    w.write(chunk)

    # --------------------------------------------------
    # 2. Split loader / cleaner
    # --------------------------------------------------
    def load_split(
        self,
        split_prefix: str,
        remove_obsolete: bool = True,
        remove_dupes: bool = True,
        remove_self_loops: bool = True,
        add_sequences: bool = True,
        outdir: Path | None = None,
        tag: str | None = None,
    ) -> pd.DataFrame:
        """
        Load, clean, and split a gold-standard PPI dataset from its raw (positive/negative) files.

        Parameters
        ----------
        split_prefix : str
            Prefix of the input files (e.g. "intra_1", "intra_0", etc.)
        remove_obsolete : bool, optional
            Remove obsolete/unreviewed entries from SwissProt, by default True
        remove_dupes : bool, optional
            Remove duplicate (interactorA, interactorB) pairs, by default True
        remove_self_loops : bool, optional
            Remove self-loops (i.e. interactorA == interactorB), by default True
        add_sequences : bool, optional
            Add corresponding SwissProt sequences to the DataFrame, by default True
        outdir : Path | None, optional
            Directory to write the processed file to, by default None (uses self.outdir)
        tag : str | None, optional
            Tag to add to the output filename, by default None (uses split_prefix)

        Returns
        -------
        pd.DataFrame
            Processed DataFrame with columns InteractorA, InteractorB, Label, and optionally SequenceA and SequenceB
        """
        outdir = Path(outdir) if outdir else self.outdir

        pos = pd.read_csv(
            self.outdir / f"{split_prefix}_pos_rr.txt",
            sep=r"\s+",
            header=None,
            names=["InteractorA", "InteractorB"],
        )
        pos["Label"] = 1
        neg = pd.read_csv(
            self.outdir / f"{split_prefix}_neg_rr.txt",
            sep=r"\s+",
            header=None,
            names=["InteractorA", "InteractorB"],
        )
        neg["Label"] = 0
        df = pd.concat([pos, neg], ignore_index=True)

        if remove_self_loops:
            df = df[df.InteractorA != df.InteractorB]

        if remove_obsolete:
            df = self._drop_obsolete(df)

        if remove_dupes:
            df = self._drop_duplicates(df)

        if add_sequences:
            df = self._add_swissprot_sequences(df)

        out_name = f"{tag or split_prefix}.csv"
        df.reset_index(drop=True).to_csv(outdir / out_name, index=False)
        return df

    # ------------------ helpers ------------------
    def _drop_obsolete(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop entries from *df* where either InteractorA or InteractorB has an obsolete
        accession number according to SwissProt.

        The obsolete accession list is fetched from UniProt if not already present
        in the same directory as the original dataset files.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with columns InteractorA, InteractorB, and optionally Label,
            SequenceA, and SequenceB

        Returns
        -------
        pd.DataFrame
            Filtered DataFrame
        """
        obsolete_file = self.outdir / "delac_sp.txt"
        if not obsolete_file.exists():
            log.info("Fetching obsolete accession list (SwissProt)")
            url = "https://ftp.ebi.ac.uk/pub/databases/uniprot/knowledgebase/docs/delac_sp.txt"
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                obsolete_file.write_bytes(r.content)
            except Exception as err:
                log.warning(f"HTTPS fetch from {url} failed: {err}. Trying fallback...")
                fallback_url = "https://ftp.uniprot.org/pub/databases/uniprot/knowledgebase/docs/delac_sp.txt"
                r = requests.get(fallback_url, timeout=30)
                r.raise_for_status()
                obsolete_file.write_bytes(r.content)

        obsolete = {
            line.strip() for line in open(obsolete_file) if re.match(r"^[A-Z]\d", line)
        }
        keep = ~df.InteractorA.isin(obsolete) & ~df.InteractorB.isin(obsolete)
        
        # Log number of obsolete entries removed
        log.info(f"Removed {len(df) - len(df[keep])} obsolete entries")
        return df[keep]

    def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop duplicate (interactorA, interactorB) pairs from *df*. The decision is based
        on a sorted string key of the two interactors, to avoid counting (A, B) and (B, A)
        as distinct pairs.

        Returns
        -------
        pd.DataFrame
            Filtered DataFrame
        """
       
        key = df.apply(
            lambda r: "_".join(sorted([r.InteractorA, r.InteractorB])), axis=1
        )
        log.info(f"Removed {len(df) - len(df[~key.duplicated()])} duplicate entries")
        return df[~key.duplicated()].copy()

    def _add_swissprot_sequences(
        self,
        df: pd.DataFrame,
        fasta_file: Path = RAW_DATA_DIR / "human_swissprot_oneliner.fasta",
    ) -> pd.DataFrame:
        """
        Add UniProt/SwissProt sequences to *df* based on InteractorA and InteractorB
        identifiers. The sequences are read from the FASTA file at *fasta_file*.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame with columns InteractorA and InteractorB
        fasta_file : Path, optional
            SwissProt FASTA file path, by default
            RAW_DATA_DIR / "human_swissprot_oneliner.fasta"

        Returns
        -------
        pd.DataFrame
            Output DataFrame with added columns SequenceA and SequenceB
        """
        if not fasta_file.exists():
            raise FileNotFoundError(
                "SwissProt FASTA missing – download separately or adjust path."
            )
        seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(fasta_file, "fasta")}
        df["SequenceA"] = df.InteractorA.map(seqs)
        df["SequenceB"] = df.InteractorB.map(seqs)
        df.dropna(subset=["SequenceA", "SequenceB"], inplace=True)
        log.info("Added SwissProt sequences to PPI dataframe.")
        return df
    
    def _print_stats(self, df: pd.DataFrame):
        log.info(f"Dataset size: {len(df)}")
        log.info(f"Positive pairs: {len(df[df.Label == 1])}")
        log.info(f"Negative pairs: {len(df[df.Label == 0])}")

# ==============================================================================
# protein_embedding.py
# ==============================================================================

"""ProtBERT per-protein and per-residue embeddings."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Dict, Literal

import pandas as pd
import torch
from gmn.progress import progress
from gmn.embedding_batches import plan_embedding_batches, resolve_embedding_device
from transformers import BertModel, BertTokenizer

from .logger_setup import get_logger
from .paths import EMB_PER_PROTEIN_DIR, EMB_PER_RESIDUE_DIR

EmbeddingMode = Literal["none", "per_protein", "per_residue"]
PROT_BERT_DIM = 1024

log = get_logger()


class ProteinEmbedding:
    def __init__(
        self,
        per_protein_dir: Path = EMB_PER_PROTEIN_DIR,
        per_residue_dir: Path = EMB_PER_RESIDUE_DIR,
        *, device: str = "auto", allow_download: bool = False,
    ):
        self.per_protein_dir = Path(per_protein_dir)
        self.per_residue_dir = Path(per_residue_dir)
        self.per_protein_dir.mkdir(parents=True, exist_ok=True)
        self.per_residue_dir.mkdir(parents=True, exist_ok=True)

        self.device = resolve_embedding_device(device)
        log.info("ProtBERT embedding device: %s", self.device)
        options = {"local_files_only": not allow_download}
        self.tokenizer = BertTokenizer.from_pretrained(
            "Rostlab/prot_bert", do_lower_case=False, **options
        )
        self.model = BertModel.from_pretrained("Rostlab/prot_bert", **options).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.device.type == "cuda":
            self.model.half()

    # --------------------------------------------------
    # Main API
    # --------------------------------------------------
    def embed_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: int = 8,
        min_len: int = 50,
        max_len: int = 10_000,
        per_residue: bool = False,
        max_batch_tokens: int = 4096,
    ):
        """Embed all unique sequences in *df* and save to disk."""
        interactor_seq = self._collect_sequences(df)
        valid = {
            pid: seq
            for pid, seq in interactor_seq.items()
            if min_len <= len(seq) < max_len
        }
        excluded = set(interactor_seq) - set(valid)
        if excluded:
            log.info(f"Excluded {len(excluded)} proteins (length filter)")

        self.embed_sequences(valid, batch_size=batch_size, per_residue=per_residue,
                             max_batch_tokens=max_batch_tokens)

    def embed_sequences(
        self,
        sequences: Mapping[str, str],
        batch_size: int = 8,
        per_residue: bool = False,
        max_batch_tokens: int = 4096,
    ) -> None:
        """Save unique proteins in length-aware batches without silent truncation."""
        sanitized = {pid: re.sub(r"[UZOB]", "X", seq) for pid, seq in sequences.items()}
        batches = list(plan_embedding_batches(sanitized, batch_size=batch_size,
                                               max_batch_tokens=max_batch_tokens))
        if not batches:
            return
        log.info("Embedding %s proteins in %s length-aware batches on %s", len(sanitized),
                 len(batches), self.device)

        def embed_batch(items):
            ids, seqs = zip(*items)
            tokens = self._tokenize(seqs).to(self.device)
            try:
                with torch.inference_mode():
                    hidden = self.model(**tokens).last_hidden_state.float().cpu()
            except torch.cuda.OutOfMemoryError:
                del tokens
                torch.cuda.empty_cache()
                if len(items) == 1:
                    raise RuntimeError(f"ProtBERT cannot fit protein {ids[0]} on CUDA; "
                                       "use a shorter sequence or a larger GPU") from None
                midpoint = len(items) // 2
                embed_batch(items[:midpoint])
                embed_batch(items[midpoint:])
                return
            for index, (pid, sequence) in enumerate(items):
                residues = hidden[index, 1:len(sequence) + 1]
                torch.save(residues.mean(0), self.per_protein_dir / f"{pid}.pt")
                if per_residue:
                    torch.save(residues, self.per_residue_dir / f"{pid}.pt")

        for items in progress(batches, desc="Compute ProtBERT embeddings", unit="batch",
                              item_label=lambda batch: f"{len(batch)} proteins, "
                              f"longest {max(len(seq) for _, seq in batch)} residues"):
            embed_batch(items)

    # ------------------ helpers ------------------
    def _collect_sequences(self, df: pd.DataFrame):
        seqs = {}
        for a, b, sa, sb in zip(
            df.InteractorA, df.InteractorB, df.SequenceA, df.SequenceB
        ):
            if a not in seqs:
                seqs[a] = sa
            if b not in seqs:
                seqs[b] = sb
        return {pid: re.sub(r"[UZOB]", "X", seq) for pid, seq in seqs.items()}

    def _tokenize(self, seqs):
        longest = max(map(len, seqs)) + 2
        if longest > self.model.config.max_position_embeddings:
            raise ValueError(f"ProtBERT accepts at most {self.model.config.max_position_embeddings - 2} residues; "
                             f"received {longest - 2}. Full sequences are never truncated.")
        tokens = self.tokenizer([" ".join(sequence) for sequence in seqs],
                                return_tensors="pt", padding=True, truncation=False,
                                add_special_tokens=True)
        if tokens.input_ids.shape[1] != longest:
            raise ValueError("ProtBERT tokenization did not preserve residue alignment")
        return tokens


def load_or_compute_embeddings(
    sequences: Mapping[str, str],
    mode: Literal["per_protein", "per_residue"] = "per_protein",
    per_protein_dir: Path = EMB_PER_PROTEIN_DIR,
    per_residue_dir: Path = EMB_PER_RESIDUE_DIR,
    batch_size: int = 8,
    compute_missing: bool = True,
    max_batch_tokens: int = 4096,
    device: str = "auto",
    allow_download: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load cached ProtBERT embeddings (`per_protein` or `per_residue`), computing any missing ones."""
    if mode not in {"per_protein", "per_residue"}:
        raise ValueError(f"Unsupported embedding mode: {mode}")

    per_protein_dir = Path(per_protein_dir)
    per_residue_dir = Path(per_residue_dir)
    target_dir = per_protein_dir if mode == "per_protein" else per_residue_dir

    loaded: Dict[str, torch.Tensor] = {}
    missing: Dict[str, str] = {}

    for pid, seq in progress(sequences.items(), desc="Load sequence embeddings",
                             unit="protein", item_label=lambda item: item[0]):
        fp = target_dir / f"{pid}.pt"
        if fp.is_file():
            tensor = torch.load(fp, map_location="cpu", weights_only=False).float()
            if mode == "per_protein" and tensor.ndim == 1 and tensor.shape[0] > 0 and torch.isfinite(tensor).all():
                loaded[pid] = tensor
                continue
            if (
                mode == "per_residue"
                and tensor.ndim == 2
                and tensor.shape[0] == len(seq)
                and tensor.shape[1] > 0
                and torch.isfinite(tensor).all()
            ):
                loaded[pid] = tensor
                continue
        missing[pid] = seq

    if missing:
        if not compute_missing:
            sample_ids = ", ".join(sorted(missing)[:5])
            raise FileNotFoundError(
                f"Missing {len(missing)} {mode} embeddings in '{target_dir}' (e.g. {sample_ids})."
            )
        log.info(f"Computing {len(missing)} missing {mode} ProtBERT embeddings...")
        embedder = ProteinEmbedding(
            per_protein_dir=per_protein_dir,
            per_residue_dir=per_residue_dir,
            device=device, allow_download=allow_download,
        )
        embedder.embed_sequences(
            missing,
            batch_size=batch_size,
            per_residue=(mode == "per_residue"),
            max_batch_tokens=max_batch_tokens,
        )
        for pid, seq in progress(missing.items(), desc="Load computed embeddings",
                                 unit="protein", item_label=lambda item: item[0]):
            fp = target_dir / f"{pid}.pt"
            tensor = torch.load(fp, map_location="cpu", weights_only=False).float()
            if mode == "per_residue" and tensor.shape[0] != len(seq):
                raise RuntimeError(
                    f"Computed per-residue embedding for {pid} has shape {tuple(tensor.shape)}, expected length {len(seq)}."
                )
            loaded[pid] = tensor

    return loaded

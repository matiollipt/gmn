"""Plan padded sequence batches within an explicit token budget."""

from collections.abc import Mapping

import torch


def resolve_embedding_device(requested="auto"):
    """Prefer CUDA, warn on automatic CPU fallback, and reject unavailable CUDA."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("embedding device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for protein embeddings but is unavailable")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "auto":
        import warnings
        warnings.warn("CUDA is unavailable; protein embeddings will run on CPU", RuntimeWarning, stacklevel=2)
    return torch.device("cpu")


def plan_embedding_batches(sequences: Mapping[str, str], *, batch_size=8,
                           max_batch_tokens=4096):
    """Group similarly sized proteins; padded tokens per batch stay within budget.

    A single sequence may exceed the token budget, but never the model's supported
    sequence length (checked by the caller). The final batch is never discarded.
    """
    if batch_size < 1 or max_batch_tokens < 1:
        raise ValueError("batch_size and max_batch_tokens must be positive")
    ordered = sorted(sequences.items(), key=lambda item: (-len(item[1]), item[0]))
    batch = []
    longest = 0
    for item in ordered:
        length = len(item[1]) + 2
        padded_tokens = max(longest, length) * (len(batch) + 1)
        if batch and (len(batch) >= batch_size or padded_tokens > max_batch_tokens):
            yield batch
            batch = []
            longest = 0
        batch.append(item)
        longest = max(longest, length)
    if batch:
        yield batch

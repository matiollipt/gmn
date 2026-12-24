"""Length-aware embedding batches and explicit accelerator behavior."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings
from unittest.mock import patch
from types import SimpleNamespace

import torch

from gmn.embedding_batches import plan_embedding_batches, resolve_embedding_device
from gmn.protein_embedding import ProteinEmbedding


class EmbeddingBatchTests(unittest.TestCase):
    def test_batches_bound_padded_tokens_and_keep_every_protein(self):
        sequences = {"short": "AC", "long": "ACDEFGHI", "middle": "ACDEFGH", "tiny": "A"}
        batches = list(plan_embedding_batches(sequences, batch_size=3, max_batch_tokens=20))
        self.assertEqual([[pid for pid, _ in batch] for batch in batches],
                         [["long", "middle"], ["short", "tiny"]])
        self.assertEqual(sorted(pid for batch in batches for pid, _ in batch), sorted(sequences))
        self.assertTrue(all(len(batch) * (max(len(seq) for _, seq in batch) + 2) <= 20
                            for batch in batches))
        self.assertEqual([[pid for pid, _ in batch] for batch in
                          plan_embedding_batches({"long": "A" * 30}, max_batch_tokens=10)],
                         [["long"]])
        with self.assertRaises(ValueError):
            list(plan_embedding_batches(sequences, batch_size=0))

    def test_cuda_selection_and_explicit_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                self.assertEqual(resolve_embedding_device("auto"), torch.device("cpu"))
            self.assertTrue(any("CPU" in str(item.message) for item in caught))
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                resolve_embedding_device("cuda")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_embedding_device("auto"), torch.device("cuda"))

    def test_saved_embeddings_keep_all_residues_after_padding(self):
        class Tokens(dict):
            @property
            def input_ids(self):
                return self["input_ids"]
            def to(self, device):
                return self

        class Tokenizer:
            calls = []
            def __call__(self, texts, **kwargs):
                self.calls.append((texts, kwargs))
                lengths = [len(text.split()) for text in texts]
                ids = torch.zeros((len(texts), max(lengths) + 2), dtype=torch.long)
                for row, length in enumerate(lengths):
                    ids[row, :length + 2] = torch.arange(length + 2)
                return Tokens(input_ids=ids)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(max_position_embeddings=16)
            def forward(self, input_ids):
                return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).float())

        tokenizer = Tokenizer()
        with TemporaryDirectory() as temp, \
             patch("gmn.protein_embedding.BertTokenizer.from_pretrained", return_value=tokenizer), \
             patch("gmn.protein_embedding.BertModel.from_pretrained", return_value=Model()):
            root = Path(temp)
            embedder = ProteinEmbedding(root / "protein", root / "residue", device="cpu")
            embedder.embed_sequences({"A": "ACDEF", "B": "ACDE", "C": "AC"},
                                     batch_size=3, max_batch_tokens=12, per_residue=True)
            self.assertEqual([len(texts) for texts, _ in tokenizer.calls], [1, 2])
            for pid, length in (("A", 5), ("B", 4), ("C", 2)):
                residues = torch.load(root / "residue" / f"{pid}.pt", weights_only=True)
                pooled = torch.load(root / "protein" / f"{pid}.pt", weights_only=True)
                self.assertEqual(tuple(residues.shape), (length, 1))
                torch.testing.assert_close(residues[:, 0], torch.arange(1, length + 1).float())
                torch.testing.assert_close(pooled, residues.mean(0))
            with self.assertRaisesRegex(ValueError, "never truncated"):
                embedder.embed_sequences({"too_long": "A" * 15})


if __name__ == "__main__":
    unittest.main()

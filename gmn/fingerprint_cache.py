"""Single-writer, bounded immutable shards with atomic index publication.

Only locally generated tensor dictionaries are loaded (weights_only=True).
Interrupted writes leave unreferenced shards, never partially published entries.
Old shards may be retained after an incremental rebuild; do not delete them while
another process holds an older index. The reader LRU is bounded in disk bytes.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

import torch

from gmn.progress import progress
from gmn.embedding_batches import plan_embedding_batches, resolve_embedding_device
from gmn.fingerprint import (SCHEMA_VERSION, build_record, digest_json, encoder_hash,
                             map_tensors, provenance, validate_record)


def embedding_identity(record):
    """Model/tokenization identity, shared across sequences from one encoder."""
    return digest_json({k: v for k, v in record["provenance"].items() if k != "sequence_sha256"})


class ShardedCache(Mapping):
    def __init__(self, directory, *, max_shard_bytes=64 * 1024**2,
                 memory_bytes=128 * 1024**2, validator=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes, self.memory_bytes = max_shard_bytes, memory_bytes
        if max_shard_bytes < 1024 or memory_bytes < 0:
            raise ValueError("invalid cache byte bounds")
        self.validator = validator
        self.index_path = self.directory / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {
            "schema_version": SCHEMA_VERSION, "entries": {}}
        if self.index.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("incompatible cache index schema")
        self._lru = OrderedDict()
        self._bytes = 0

    def __len__(self):
        return len(self.index["entries"])

    def __iter__(self):
        return iter(self.index["entries"])

    def __contains__(self, key):
        return key in self.index["entries"]

    @property
    def identifier(self):
        return digest_json(self.index)

    def _load(self, key):
        entry = self.index["entries"][key]
        name = entry["shard"]
        if Path(name).name != name:
            raise ValueError("invalid shard path")
        if name in self._lru:
            self._lru.move_to_end(name)
            return self._lru[name][0][key]
        path = self.directory / name
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"incomplete shard: {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"corrupt shard: {name}")
        shard = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if len(data) <= self.memory_bytes:
            while self._lru and self._bytes + len(data) > self.memory_bytes:
                _, (_, size) = self._lru.popitem(last=False)
                self._bytes -= size
            self._lru[name] = (shard, len(data))
            self._bytes += len(data)
        return shard[key]

    def get_valid(self, key, expected):
        entry = self.index["entries"][key]
        if entry["provenance_id"] != digest_json(expected):
            raise ValueError(f"incompatible cache entry: {key}")
        return self[key]

    def __getitem__(self, key):
        record = self._load(key)
        if digest_json(record["provenance"]) != self.index["entries"][key]["provenance_id"]:
            raise ValueError(f"invalid provenance: {key}")
        if self.validator:
            self.validator(record)
        # Callers can mask inputs without corrupting a subsequent lookup.
        return map_tensors(record, lambda x: x.clone())

    def put_many(self, records):
        """Consume (key, record) incrementally, packing <= max_shard_bytes per shard."""
        pending = {}

        def serialize(values):
            stream = io.BytesIO()
            torch.save(values, stream)
            return stream.getvalue()

        def flush(values, data):
            if not values:
                return
            name = f"shard-{uuid.uuid4().hex}.pt"
            temporary = self.directory / (name + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(self.directory / name)
            for key, record in values.items():
                self.index["entries"][key] = dict(shard=name, bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), provenance_id=digest_json(record["provenance"]))
            temp_index = self.directory / f"index-{uuid.uuid4().hex}.tmp"
            temp_index.write_text(json.dumps(self.index, sort_keys=True, indent=2))
            os.replace(temp_index, self.index_path)

        for key, record in records:
            if self.validator:
                self.validator(record)
            candidate = {**pending, key: record}
            data = serialize(candidate)
            if len(data) > self.max_shard_bytes:
                if pending:
                    flush(pending, serialize(pending))
                pending = {key: record}
                if len(serialize(pending)) > self.max_shard_bytes:
                    raise ValueError(f"{key} exceeds max_shard_bytes; increase the explicit shard bound")
            else:
                pending = candidate
        if pending:
            flush(pending, serialize(pending))


class FingerprintCache(ShardedCache):
    def __init__(self, directory, **kwargs):
        super().__init__(directory, validator=validate_record, **kwargs)


def build_cache(graphs, sequence_cache, encoder, config, directory, **cache_options):
    """Rebuild changed/missing/corrupt entries only; embedding cache stays independent."""
    cache = FingerprintCache(directory, **cache_options)
    encoder.eval().requires_grad_(False)
    encoder.zero_grad(set_to_none=True)
    encoder_id = encoder_hash(encoder)
    report = {"rebuilt": [], "reused": [], "encoder_sha256": encoder_id}

    def records():
        embedding_encoder = None
        for pid in progress(graphs, desc="Build/reuse fingerprint cache", unit="protein",
                            item_label=lambda pid: f"{pid} | rebuilt={len(report['rebuilt'])}, reused={len(report['reused'])}"):
            graph, emb = graphs[pid], sequence_cache[pid]
            validate_embedding(emb, graph.sequence, config)
            tensor, identity = emb["residues"], embedding_identity(emb)
            if embedding_encoder is not None and embedding_encoder != identity:
                raise ValueError("mixed sequence encoders in the embedding cache")
            embedding_encoder = identity
            expected = provenance(graph, tensor, encoder_id, config, identity)
            try:
                cache.get_valid(pid, expected)
                report["reused"].append(pid)
            except (KeyError, ValueError, OSError, RuntimeError, EOFError):
                report["rebuilt"].append(pid)
                yield pid, build_record(graph, tensor, encoder, config, identity, encoder_id=encoder_id)

    cache.put_many(records())
    report["cache_id"] = cache.identifier
    return cache, report


def embedding_provenance(sequence, config, *, resolved_revision, weights_sha256):
    return dict(schema_version=SCHEMA_VERSION,
                sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                model=config.embedding_model, requested_revision=config.embedding_revision,
                resolved_revision=resolved_revision, weights_sha256=weights_sha256,
                tokenization=config.tokenization_version, dimension=config.sequence_dim)


def validate_embedding(record, sequence=None, config=None):
    try:
        p, residues = record["provenance"], record["residues"]
        seq = record["sequence"]
        if (p["schema_version"] != SCHEMA_VERSION or residues.shape != (len(seq), p["dimension"])
                or not torch.isfinite(residues).all()
                or p["sequence_sha256"] != hashlib.sha256(seq.encode()).hexdigest()
                or not p["resolved_revision"] or not p["weights_sha256"]):
            raise ValueError("invalid sequence embedding record")
        if sequence is not None and sequence != seq:
            raise ValueError("sequence embedding mismatch")
        if config and (p["model"] != config.embedding_model
                or p["requested_revision"] != config.embedding_revision
                or p["tokenization"] != config.tokenization_version
                or p["dimension"] != config.sequence_dim):
            raise ValueError("incompatible embedding model/tokenization")
    except (KeyError, TypeError) as error:
        raise ValueError("incomplete embedding provenance") from error


class ProtBERTResidues:
    """Full-sequence frozen inference. Downloads require allow_download=True.

    The resolved model revision and weight hash are recorded. No truncation or
    independently embedded windows: token count must equal sequence length + 2.
    """
    def __init__(self, config, *, allow_download=False, device="auto",
                 batch_size=8, max_batch_tokens=4096):
        from transformers import BertModel, BertTokenizer
        self.config, self.device = config, resolve_embedding_device(device)
        self.batch_size, self.max_batch_tokens = batch_size, max_batch_tokens
        print(f"ProtBERT sequence embedding device: {self.device}")
        options = dict(revision=config.embedding_revision, local_files_only=not allow_download)
        self.tokenizer = BertTokenizer.from_pretrained(config.embedding_model, do_lower_case=False, **options)
        self.model = BertModel.from_pretrained(config.embedding_model, **options).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.device.type == "cuda":
            self.model.half()  # Reduce GPU memory and speed up supported half-precision inference.
        self.revision = getattr(self.model.config, "_commit_hash", None) or config.embedding_revision
        self.weights_id = encoder_hash(self.model)

    def expected(self, sequence):
        return embedding_provenance(sequence, self.config, resolved_revision=self.revision,
                                    weights_sha256=self.weights_id)

    def _embed_batch(self, items):
        ids, sequences = zip(*items)
        max_tokens = max(map(len, sequences)) + 2
        if max_tokens > self.model.config.max_position_embeddings:
            raise ValueError(f"ProtBERT accepts at most {self.model.config.max_position_embeddings - 2} "
                             f"residues; {ids[0]} has {max_tokens - 2}. No truncation is applied.")
        tokens = self.tokenizer([" ".join(sequence) for sequence in sequences],
                                return_tensors="pt", padding=True, truncation=False).to(self.device)
        if tokens.input_ids.shape[1] != max_tokens:
            raise ValueError("ProtBERT tokenization did not preserve residue alignment")
        try:
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state.float().cpu()
        except torch.cuda.OutOfMemoryError:
            del tokens
            torch.cuda.empty_cache()
            if len(items) == 1:
                raise RuntimeError(f"ProtBERT cannot fit protein {ids[0]} on CUDA") from None
            half = len(items) // 2
            yield from self._embed_batch(items[:half])
            yield from self._embed_batch(items[half:])
            return
        for index, (pid, sequence) in enumerate(items):
            record = dict(sequence=sequence,
                          residues=hidden[index, 1:len(sequence) + 1].contiguous(),
                          provenance=self.expected(sequence))
            validate_embedding(record, sequence, self.config)
            yield pid, record

    def embed_many(self, sequences):
        """Yield provenance-backed records in length-aware, bounded GPU batches."""
        batches = list(plan_embedding_batches(sequences, batch_size=self.batch_size,
                                               max_batch_tokens=self.max_batch_tokens))
        for items in progress(batches, desc="Compute frozen ProtBERT residues", unit="batch",
                              item_label=lambda batch: f"{len(batch)} proteins, "
                              f"longest {max(len(seq) for _, seq in batch)} residues"):
            yield from self._embed_batch(items)

    def __call__(self, sequence):
        return next(self.embed_many({"protein": sequence}))[1]


def build_sequence_cache(sequences, embedder, directory, **options):
    cache = ShardedCache(directory, validator=validate_embedding, **options)
    def records():
        missing = {}
        for pid, sequence in progress(sequences.items(), desc="Inspect sequence cache", unit="protein",
                                      item_label=lambda item: item[0]):
            try:
                cache.get_valid(pid, embedder.expected(sequence))
            except (KeyError, ValueError, OSError, RuntimeError, EOFError):
                missing[pid] = sequence
        if hasattr(embedder, "embed_many"):
            yield from embedder.embed_many(missing)
        else:
            for pid, sequence in missing.items():
                yield pid, embedder(sequence)
    cache.put_many(records())
    return cache

"""Small offline fixtures for tests/notebooks; synthetic embeddings are NOT ProtBERT.

No downloads, no gold-standard metrics, no biological claims. Outputs are kept in
the supplied run directory, separate from production caches/checkpoints.
"""
from pathlib import Path

import pandas as pd
import torch

from gmn.fingerprint import FingerprintConfig, StructuralPredictor, FusionPredictor
from gmn.fingerprint_cache import (ShardedCache, build_cache, embedding_provenance, validate_embedding)
from gmn.fingerprint_training import TrainingConfig, fit, seed_everything, save_run
from gmn.progress import progress
from gmn.variational_ppi import build_protein_graph


def synthetic_problem(seed=42):
    generator = torch.Generator().manual_seed(seed)
    config = FingerprintConfig(structural_dim=8, sequence_dim=6, projection_hidden=16,
        projection_dim=8, dropout=.1, embedding_model="synthetic-fixture",
        embedding_revision="fixture-v1", tokenization_version="synthetic-full-sequence-v1")
    graphs, embeddings, splits = {}, {}, {}
    for s, split in progress(list(enumerate(("train", "val", "test"))),
                             desc="Prepare synthetic protein splits", unit="split", item_label=lambda item: item[1]):
        ids = [f"{split}_{j}" for j in range(4)]
        for j, pid in enumerate(ids):
            sequence = "ACDEFGHIKLMNPQRSTVWY"[s+j:s+j+5+j]
            coords = torch.randn(len(sequence), 3, generator=generator) * 5
            graphs[pid] = build_protein_graph(pid, sequence, coords)
            tensor = torch.randn(len(sequence), config.sequence_dim, generator=generator)
            embeddings[pid] = dict(sequence=sequence, residues=tensor,
                provenance=embedding_provenance(sequence, config,
                    resolved_revision="fixture-v1", weights_sha256="synthetic-no-model"))
        splits[split] = pd.DataFrame([
            dict(InteractorA=ids[a], InteractorB=ids[b], Label=label,
                 SequenceA=graphs[ids[a]].sequence, SequenceB=graphs[ids[b]].sequence)
            for a, b, label in [(0, 1, 1), (0, 2, 0), (1, 3, 0), (2, 3, 1)]])
    return config, graphs, embeddings, splits


def offline_run(directory, *, seed=42, epochs=2):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    config, graphs, embeddings, splits = synthetic_problem(seed)
    training = TrainingConfig(epochs=epochs, patience=2, batch_size=4, seed=seed)
    structural = StructuralPredictor(config)
    stage1 = fit(structural, splits, graphs, training)
    torch.save(stage1, directory / "structural.pt")
    sequence_cache = ShardedCache(directory / "sequence", validator=validate_embedding)
    sequence_cache.put_many(embeddings.items())
    cache, cache_report = build_cache(graphs, sequence_cache, structural.encoder, config, directory / "cache")
    fusion = FusionPredictor(config)
    stage2 = fit(fusion, splits, cache, training, upstream=dict(
        encoder_sha256=stage1["encoder_sha256"], cache_id=cache.identifier, fixture=True))
    predictions = save_run(directory / "fusion", fusion, stage2, splits, cache)
    return dict(config=config, training=training, graphs=graphs, embeddings=sequence_cache, splits=splits,
                structural=structural, model=fusion, cache=cache, cache_report=cache_report,
                stage1=stage1, stage2=stage2, predictions=predictions)

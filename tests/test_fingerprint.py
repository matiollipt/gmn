"""Offline acceptance tests for cached structural/sequence PPI fingerprints."""
from dataclasses import replace, asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd
import torch

from gmn.fingerprint import (FusionPredictor, StructuralPredictor, build_record, neighborhoods,
    provenance, encoder_hash, validate_record, digest_json)
from gmn.fingerprint_cache import (FingerprintCache, ShardedCache, build_cache, validate_embedding,
    embedding_identity, embedding_provenance, ProtBERTResidues, build_sequence_cache)
from gmn.fingerprint_demo import synthetic_problem, offline_run
from gmn.fingerprint_explain import explain_pair, mask_neighborhoods, structural_intervention
from gmn.fingerprint_training import (TrainingConfig, CachedPairs, audit_splits, eligible_cohort,
    fit, evaluate, load_checkpoint, seed_everything, validate_fusion_source, ablations, compare_variants)
from gmn.variational_ppi import build_protein_graph


class FingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        seed_everything(42)
        self.config, self.graphs, self.embeddings, self.splits = synthetic_problem()
        self.structural = StructuralPredictor(self.config)
        self.model = FusionPredictor(self.config).eval()

    def record(self, pid="train_0", graph=None):
        emb = self.embeddings[pid]
        return build_record(graph or self.graphs[pid], emb["residues"], self.structural.encoder,
                            self.config, embedding_identity(emb))

    def test_strict_neighborhood_mapping_overlap_singleton(self):
        pos = torch.tensor([[0., 0, 0], [8., 0, 0], [3., 0, 0], [16., 0, 0]])
        seq = torch.tensor([0, 7, 12, 19])
        small, middle, large = neighborhoods(pos, seq)
        self.assertEqual(small["sequence_members"][:2].tolist(), [0, 12])
        self.assertEqual(middle["sequence_members"][:3].tolist(), [0, 7, 12])
        self.assertNotIn(19, large["sequence_members"][:large["offsets"][1]].tolist())
        self.assertTrue((torch.diff(small["offsets"]) > 0).all())
        self.assertEqual(neighborhoods(pos[:1], seq[:1])[0]["members"].tolist(), [0])
        # Residue 12 belongs to the neighborhoods centered at both 0 and 7.
        self.assertIn(12, small["sequence_members"][small["offsets"][1]:small["offsets"][2]].tolist())

    def test_dimensions_gates_masking_and_backward(self):
        a, b = self.record(), self.record("train_1")
        fp, details = self.model.encode(a)
        self.assertEqual(fp.shape, (2*self.config.projection_dim,))
        torch.testing.assert_close(details["modality_weights"].sum(-1), torch.ones(len(a["seq_pos"]), 3))
        torch.testing.assert_close(details["scale_weights"].sum(-1), torch.ones(len(a["seq_pos"])))
        _, masked = self.model.encode(a, remove=("sequence",), remove_scales=(12.,))
        self.assertEqual(float(masked["modality_weights"][:, :, 1].sum().detach()), 0.)
        self.assertEqual(float(masked["scale_weights"][:, 1].sum().detach()), 0.)
        with self.assertRaises(ValueError):
            self.model.encode(a, remove=("structure", "sequence", "context"))
        before = a["structure"].clone()
        changed = mask_neighborhoods(a, [0])
        torch.testing.assert_close(a["structure"], before)
        self.assertEqual(float(changed["structure"][0].sum()), 0.)
        logits = self.model([a, b], [0, 1], [1, 0])
        self.assertTrue(torch.isfinite(logits).all())
        torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones(2)).backward()
        for component in (self.model.projections, self.model.modality_gates, self.model.scale_gate, self.model.classifier):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in component.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.structural.encoder.parameters()))

    def test_rigid_motion_permutation_and_pair_symmetry(self):
        a, b = self.record(), self.record("train_1")
        score = self.model.predict([a, b], [0], [1])
        torch.testing.assert_close(score, self.model.predict([a, b], [1], [0]), rtol=0, atol=0)
        graph = self.graphs["train_0"]
        rotation = torch.tensor([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        moved = build_protein_graph(graph.uniprot_id, graph.sequence, graph.pos @ rotation + 5)
        torch.testing.assert_close(score, self.model.predict([self.record(graph=moved), b], [0], [1]), rtol=1e-5, atol=1e-6)
        order = torch.randperm(graph.num_nodes)
        inverse = order.argsort()
        permuted = graph.clone()
        for key in ("x", "pos", "residue_features", "seq_pos", "seq_pe"):
            permuted[key] = graph[key][order]
        permuted.edge_index = inverse[graph.edge_index]
        permuted.spatial_edge_index = inverse[graph.spatial_edge_index]
        record = self.record(graph=permuted)
        torch.testing.assert_close(record["sequence_residues"], a["sequence_residues"][order])
        torch.testing.assert_close(score, self.model.predict([record, b], [0], [1]), rtol=1e-5, atol=1e-6)

    def test_shards_bounded_lazy_exact_online_and_corruption(self):
        records = {pid: self.record(pid) for pid in self.graphs}
        with tempfile.TemporaryDirectory() as temp:
            cache = FingerprintCache(temp, max_shard_bytes=50000, memory_bytes=50000)
            cache.put_many(records.items())
            self.assertGreater(len(list(Path(temp).glob("shard-*.pt"))), 1)
            self.assertTrue(all(p.stat().st_size <= 50000 for p in Path(temp).glob("shard-*.pt")))
            ids = list(records)
            expected = self.model.predict(list(records.values()), [0, 2], [1, 3])
            actual = self.model.predict([cache[pid] for pid in ids], [0, 2], [1, 3])
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertLessEqual(cache._bytes, 50000)
            value = cache[ids[0]]
            value["structure"].zero_()
            torch.testing.assert_close(cache[ids[0]]["structure"], records[ids[0]]["structure"])
            shard = Path(temp) / cache.index["entries"][ids[0]]["shard"]
            shard.write_bytes(b"broken")
            reopened = FingerprintCache(temp)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                reopened[ids[0]]

    def test_incremental_invalidation_and_projection_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            cache, report = build_cache(self.graphs, self.embeddings, self.structural.encoder, self.config, temp)
            self.assertEqual(len(report["rebuilt"]), len(self.graphs))
            changed_projection = replace(self.config, projection_hidden=23, projection_dim=11)
            _, report = build_cache(self.graphs, self.embeddings, self.structural.encoder, changed_projection, temp)
            self.assertFalse(report["rebuilt"])
            previous = dict(cache.index["entries"])
            graph = self.graphs["train_0"]
            self.graphs["train_0"] = build_protein_graph(graph.uniprot_id, graph.sequence, graph.pos + 2)
            cache, report = build_cache(self.graphs, self.embeddings, self.structural.encoder, self.config, temp)
            self.assertEqual(report["rebuilt"], ["train_0"])
            self.assertEqual(previous["val_0"], cache.index["entries"]["val_0"])
            with torch.no_grad():
                next(self.structural.encoder.parameters()).add_(1)
            _, report = build_cache(self.graphs, self.embeddings, self.structural.encoder, self.config, temp)
            self.assertEqual(len(report["rebuilt"]), len(self.graphs))
            _, report = build_cache(self.graphs, self.embeddings, self.structural.encoder,
                                     replace(self.config, radii=(7.,)), temp)
            self.assertEqual(len(report["rebuilt"]), len(self.graphs))
            self.embeddings["train_0"]["residues"].add_(1)
            _, report = build_cache(self.graphs, self.embeddings, self.structural.encoder,
                                     replace(self.config, radii=(7.,)), temp)
            self.assertEqual(report["rebuilt"], ["train_0"])
            changed_sequence = "Y" + graph.sequence[1:]
            self.graphs["train_0"] = build_protein_graph(graph.uniprot_id, changed_sequence, graph.pos)
            emb = self.embeddings["train_0"]
            emb["sequence"] = changed_sequence
            emb["provenance"] = embedding_provenance(changed_sequence, self.config,
                resolved_revision="fixture-v1", weights_sha256="synthetic-no-model")
            _, report = build_cache(self.graphs, self.embeddings, self.structural.encoder,
                                     replace(self.config, radii=(7.,)), temp)
            self.assertEqual(report["rebuilt"], ["train_0"])

    def test_protbert_full_sequence_frozen_tokenization_and_cache_identity(self):
        class Tokens(dict):
            @property
            def input_ids(self):
                return self["input_ids"]
            def to(self, device):
                return self

        class Tokenizer:
            def __call__(self, text, **kwargs):
                self.text, self.options = text, kwargs
                lengths = [len(item.split()) for item in text]
                input_ids = torch.zeros((len(text), max(lengths) + 2), dtype=torch.long)
                for index, length in enumerate(lengths):
                    input_ids[index, :length + 2] = torch.arange(length + 2)
                return Tokens(input_ids=input_ids)

        class Encoder(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(dim))
                self.config = SimpleNamespace(_commit_hash="resolved-model", max_position_embeddings=1502)
            def forward(self, input_ids):
                return SimpleNamespace(last_hidden_state=input_ids[:, :, None].float()*self.weight)

        tokenizer, encoder = Tokenizer(), Encoder(self.config.sequence_dim)
        with patch("transformers.BertTokenizer.from_pretrained", return_value=tokenizer) as token_loader, \
             patch("transformers.BertModel.from_pretrained", return_value=encoder):
            provider = ProtBERTResidues(self.config, device="cpu")
            record = provider("ACDE")
            self.assertEqual(tokenizer.text, ["A C D E"])
            self.assertFalse(tokenizer.options["truncation"])
            self.assertTrue(token_loader.call_args.kwargs["local_files_only"])
            self.assertFalse(encoder.training)
            self.assertFalse(encoder.weight.requires_grad)
            torch.testing.assert_close(record["residues"][:, 0], torch.arange(1, 5).float())
            with tempfile.TemporaryDirectory() as temp:
                cache = build_sequence_cache({"A": "ACDE"}, provider, temp)
                old_index = cache.identifier
                same = build_sequence_cache({"A": "ACDE"}, provider, temp)
                self.assertEqual(old_index, same.identifier)
                changed = build_sequence_cache({"A": "AAAA"}, provider, temp)
                self.assertNotEqual(old_index, changed.identifier)
            encoder.config.max_position_embeddings = 3
            with self.assertRaisesRegex(ValueError, "truncation"):
                provider("ACDE")

    def test_three_cli_operations_local_pdbs_and_no_network(self):
        from scripts.train_fingerprint import main
        from gmn.fingerprint_training import LocalGraphs
        from Bio.SeqUtils import seq3
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(asdict(self.config)))
            structure_dir = root / "pdb"
            structure_dir.mkdir()
            for pid, graph in self.graphs.items():
                lines = []
                for i, (aa, coords) in enumerate(zip(graph.sequence, graph.pos.tolist()), 1):
                    x, y, z = coords
                    lines.append(f"ATOM  {i:5d}  CA  {seq3(aa).upper()} A{i:4d}    "
                                 f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{80.:6.2f}           C\n")
                (structure_dir/f"{pid}.pdb").write_text("".join(lines)+"END\n")
            sequence_cache = ShardedCache(root / "cache" / "sequence", validator=validate_embedding)
            sequence_cache.put_many(self.embeddings.items())
            options = ["--config", str(config_path), "--output", str(root/"runs"),
                       "--cache-dir", str(root/"cache"), "--epochs", "1", "--batch-size", "4"]
            with patch("scripts.train_fingerprint.load_splits", return_value=self.splits), \
                 patch("scripts.train_fingerprint.LocalGraphs", side_effect=lambda seq, cfg: LocalGraphs(seq, cfg, structure_dir, cache_dir=root/"graphs")), \
                 patch("requests.sessions.Session.request", side_effect=AssertionError("network disabled")):
                for operation in ("structural", "cache", "fusion"):
                    main([operation, *options])
                # Width-only change must train from the same upstream cache.
                config_path.write_text(json.dumps(asdict(replace(self.config, projection_dim=5))))
                main(["fusion", *options])
            manifest = json.loads((root/"runs"/"fusion"/"manifest.json").read_text())
            self.assertEqual(manifest["config"]["projection_dim"], 5)
            self.assertIn("source_split_manifest", manifest)
            from notebooks.fingerprint_analysis import workflow
            with patch("notebooks.fingerprint_analysis.FINGERPRINT_RUN_DIR", root/"runs"), \
                 patch("notebooks.fingerprint_analysis.FINGERPRINT_CACHE_DIR", root/"cache"), \
                 patch("notebooks.fingerprint_analysis.load_splits", return_value=self.splits), \
                 patch("notebooks.fingerprint_analysis.LocalGraphs", side_effect=lambda seq, cfg: LocalGraphs(seq, cfg, structure_dir, cache_dir=root/"graphs")):
                production = workflow(root/"notebook", offline=False)
                self.assertEqual(production["config"].projection_dim, 5)
                changed_pdb = structure_dir / "train_0.pdb"
                changed_pdb.write_text("REMARK changed source\n" + changed_pdb.read_text())
                with self.assertRaisesRegex(ValueError, "incompatible cache"):
                    workflow(root/"notebook", offline=False)

    def test_sequence_incompatibility_incomplete_entries_and_mixed_encoders(self):
        a = self.record()
        changed = {**a, "sequence": "AAAAA"}
        with self.assertRaises(ValueError):
            validate_record(changed)
        changed = dict(a)
        del changed["membership"]
        with self.assertRaises(ValueError):
            validate_record(changed)
        with self.assertRaises(ValueError):
            validate_embedding(self.embeddings["train_0"], "AAAAA", self.config)
        with self.assertRaisesRegex(ValueError, "different upstream"):
            validate_fusion_source({"train_0": a}, self.config, "wrong", ["train_0"])
        p = provenance(self.graphs["train_0"], self.embeddings["train_0"]["residues"],
                       encoder_hash(self.structural.encoder), self.config, "changed-model")
        with self.assertRaises(ValueError):
            validate_record(a, p)

    def test_audit_attrition_and_deduplication(self):
        audit, _ = audit_splits(self.splits)
        self.assertTrue(all(v == 0 for v in audit["protein_overlap"].values()))
        duplicate = self.splits["train"].iloc[[0]].copy()
        duplicate[["InteractorA", "InteractorB"]] = duplicate[["InteractorB", "InteractorA"]].values
        duplicate.Label = 0
        with self.assertRaises(ValueError):
            audit_splits({**self.splits, "test": duplicate})
        incomplete = {pid: g for pid, g in self.graphs.items() if pid != "train_0"}
        cohort, report = eligible_cohort(self.splits, incomplete, self.embeddings, self.config)
        self.assertEqual(len(cohort["train"]), 2)
        self.assertEqual(sum(r["excluded"] for r in report["attrition"]), 2)
        records, a, b, _, ids = next(CachedPairs(self.splits["train"], self.graphs, 4).batches())
        self.assertEqual(len(records), 4)
        self.assertEqual(a[0], a[1])

    def test_training_isolation_reproducibility_and_checkpoint(self):
        training = TrainingConfig(epochs=2, batch_size=4, patience=2)
        # Test features may be absent: fit must not read them.
        train_val_graphs = {k: v for k, v in self.graphs.items() if not k.startswith("test")}
        seed_everything(42)
        structural = StructuralPredictor(self.config)
        run = fit(structural, self.splits, train_val_graphs, training)
        seed_everything(42)
        repeat = StructuralPredictor(self.config)
        run2 = fit(repeat, self.splits, train_val_graphs, training)
        self.assertEqual(run["history"], run2["history"])
        for name in run["state_dict"]:
            torch.testing.assert_close(run["state_dict"][name], run2["state_dict"][name], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as temp:
            cache, _ = build_cache(train_val_graphs, self.embeddings, structural.encoder, self.config, Path(temp)/"cache")
            before = encoder_hash(structural.encoder)
            fusion = FusionPredictor(self.config)
            run = fit(fusion, self.splits, cache, training)
            self.assertEqual(before, encoder_hash(structural.encoder))
            self.assertTrue(all(not p.requires_grad for p in structural.encoder.parameters()))
            path = Path(temp)/"checkpoint.pt"
            torch.save(run, path)
            loaded, restored = load_checkpoint(path)
            pd.testing.assert_frame_equal(evaluate(fusion, self.splits["val"], cache),
                                          evaluate(loaded, self.splits["val"], cache))
            self.assertEqual(restored["optimizer_split"], "train")

    def test_explanations_random_controls_and_structural_recomputation(self):
        a, b = self.record(), self.record("train_1")
        result = explain_pair(self.model, a, b, seed=77, random_repeats=3)
        repeated = explain_pair(self.model, a, b, seed=77, random_repeats=3)
        self.assertEqual(result["masking"], repeated["masking"])
        self.assertEqual(result["proteins"][0]["seq_pos"].tolist(), a["seq_pos"].tolist())
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        graph = self.graphs["train_0"]
        updated = structural_intervention(graph, self.embeddings["train_0"]["residues"],
            self.structural.encoder, self.config, a["provenance"]["embedding_id"], coords=graph.pos*3)
        self.assertNotEqual(a["provenance"]["graph_sha256"], updated["provenance"]["graph_sha256"])
        self.assertFalse(torch.allclose(a["structural_residues"], updated["structural_residues"]))
        radius_change = structural_intervention(graph, self.embeddings["train_0"]["residues"],
            self.structural.encoder, self.config, a["provenance"]["embedding_id"], radius=6.)
        with self.assertRaisesRegex(ValueError, "explicit opt-in"):
            self.model.predict([radius_change, b], [0], [1])
        self.assertTrue(torch.isfinite(self.model.predict([radius_change, b], [0], [1],
                                                          allow_structural_intervention=True)).all())

    def test_ablation_inputs_cannot_leak_through_gates(self):
        a = self.record()
        changed = {**a, "sequence_features": a["sequence_features"] + 1000, "context": a["context"] + 500}
        model = FusionPredictor(replace(self.config, modalities=("structure",))).eval()
        torch.testing.assert_close(model.encode(a)[0], model.encode(changed)[0], rtol=0, atol=0)
        for name, config in ablations(self.config).items():
            fp, gates = FusionPredictor(config).eval().encode(a)
            self.assertTrue(torch.isfinite(fp).all(), name)
            if name == "equal_weights":
                torch.testing.assert_close(gates["modality_weights"], torch.full_like(gates["modality_weights"], 1/3))

    def test_offline_end_to_end_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            run = offline_run(temp, epochs=1)
            self.assertTrue((Path(temp)/"fusion"/"reliability.png").is_file())
            manifest = json.loads((Path(temp)/"fusion"/"manifest.json").read_text())
            self.assertEqual(manifest["upstream"]["cache_id"], run["cache"].identifier)
            exported = run["model"].export(run["cache"]["train_0"])
            self.assertIn("membership", exported)
            result = compare_variants(run["splits"], run["cache"], run["config"],
                replace(run["training"], epochs=1), Path(temp)/"comparison",
                encoder_id=run["stage1"]["encoder_sha256"], seeds=(42, 43, 44),
                variants={"learned": run["config"]})
            self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()

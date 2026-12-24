"""Offline CPU sanity and regression checks for all four variational backbones.

Run: uv run python -m unittest discover -s tests -p 'test_variational_ppi.py' -v
"""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from gmn.datasets import GraphletPairDataset, collate_graphlet_pairs
from gmn.variational_ppi import (
    GNNBackbone, ProteinPairDataset, VariationalPPIPredictor,
    build_protein_graph, compose_residue_features, joint_loss, protein_graph_from_pdb,
    sinusoidal_encoding,
)


def problem():
    graphs = {
        "P1": build_protein_graph("P1", "ACDE", [[0, 0, 0], [3, 0, 0],
                                                   [6, 1, 0], [15, 1, 0]]),
        "P2": build_protein_graph("P2", "FGH", [[0, 0, 0], [4, 0, 0], [13, 2, 0]]),
        "P3": build_protein_graph("P3", "IK", [[0, 0, 0], [4, 2, 0]]),
    }
    pairs = pd.DataFrame({"InteractorA": ["P1", "P2", "P1"],
                          "InteractorB": ["P2", "P3", "P3"], "Label": [1, 0, 1]})
    dataset = ProteinPairDataset(pairs, graphs)
    return graphs, pairs, collate_graphlet_pairs([dataset[i] for i in range(len(dataset))])


def permute(graph, order):
    result = graph.clone()
    inverse = torch.argsort(order)
    for name in ("x", "pos", "seq_pos", "seq_pe", "residue_features"):
        result[name] = graph[name][order]
    result.edge_index = inverse[graph.edge_index]
    result.spatial_edge_index = inverse[graph.spatial_edge_index]
    return result


def write_pdb(path):
    lines = []
    for i, (residue, x) in enumerate((("ALA", 0.0), ("CYS", 3.8)), 1):
        lines.append(f"ATOM  {i:5d}  CA  {residue} A{i:4d}    "
                     f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}           C\n")
    path.write_text("".join(lines) + "END\n")


class VariationalPPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)

    def test_all_backbones_forward_backward_and_optimizer(self):
        _, _, (a, b, y) = problem()
        for backbone in ("gcn", "sage", "gat", "gin"):
            with self.subTest(backbone=backbone):
                model = VariationalPPIPredictor(backbone_type=backbone, hidden_dim=16,
                                                latent_dim=8)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                before = model.mu_head.weight.detach().clone()
                output = model(a, b)
                self.assertEqual(output.logits.shape, (3,))
                self.assertEqual(output.fingerprints.mu.shape, (3, 8))
                self.assertEqual(output.reconstruction.features.shape, (9, 20))
                torch.testing.assert_close(output.a.z[0], output.a.z[2], rtol=0, atol=0)
                torch.testing.assert_close(output.a.z[1], output.b.z[0], rtol=0, atol=0)
                losses = joint_loss(output, y)
                for value in losses.values():
                    self.assertTrue(torch.isfinite(value).all())
                losses["total"].backward()
                for module in (model.backbone, model.mu_head, model.logvar_head,
                               model.residue_decoder, model.feature_decoder, model.classifier):
                    gradients = [p.grad for p in module.parameters() if p.requires_grad]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)
                optimizer.step()
                self.assertFalse(torch.equal(before, model.mu_head.weight))

    def test_normalized_pooling_keeps_long_graph_logits_finite(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY" * 5
        graph = build_protein_graph("LONG", sequence, [[float(i) * 3, 0., 0.] for i in range(len(sequence))])
        model = VariationalPPIPredictor(hidden_dim=16, latent_dim=8, normalize_pooled=True)
        output = model(graph, graph, sample=False)
        self.assertTrue(torch.isfinite(output.logits).all())
        self.assertTrue(torch.isfinite(output.fingerprints.mu).all())
        self.assertLess(float(output.fingerprints.mu.detach().abs().max()), 5.0)
        joint_loss(output, torch.tensor([1.]))["total"].backward()
        self.assertTrue(torch.isfinite(model.mu_head.weight.grad).all())

    def test_gated_residue_streams_learn_separate_feature_weights(self):
        graphs, pairs, _ = problem()
        for graph in graphs.values():
            sequence_channels = torch.randn((graph.num_nodes, 4))
            graph.residue_features = torch.cat((graph.residue_features, sequence_channels), dim=1)
            # The gated path keeps structural channels in x and reads sequence channels separately.
            graph.x = torch.cat((graph.residue_features[:, :20], graph.seq_pe), dim=1)
        dataset = ProteinPairDataset(pairs, graphs)
        a, b, labels = collate_graphlet_pairs([dataset[i] for i in range(len(dataset))])
        model = VariationalPPIPredictor(residue_dim=24, hidden_dim=16, latent_dim=8,
                                        normalize_pooled=True, feature_fusion="gated_residue")
        _, gate_before = model.fuse_residue_features(a)
        torch.testing.assert_close(gate_before, torch.full_like(gate_before, 0.5))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        loss = joint_loss(model(a, b, sample=False), labels)["total"]
        loss.backward()
        self.assertGreater(float(model.feature_gate.weight.grad.abs().sum()), 0)
        optimizer.step()
        _, gate_after = model.fuse_residue_features(a)
        self.assertFalse(torch.equal(gate_before, gate_after))

    def test_graph_union_distances_and_batching(self):
        graph = build_protein_graph("P1", "ACD", [[0, 0, 0], [10, 0, 0], [2, 0, 0]])
        edges = {tuple(pair) for pair in graph.edge_index.T.tolist()}
        self.assertEqual(edges, {(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)})
        self.assertEqual(set(map(tuple, graph.spatial_edge_index.T.tolist())), {(0, 2), (2, 0)})
        torch.testing.assert_close(graph.edge_attr[:, 0],
                                   (graph.pos[graph.edge_index[0]] - graph.pos[graph.edge_index[1]]).norm(dim=-1))
        self.assertEqual(graph.x.shape, (3, 36))
        torch.testing.assert_close(graph.residue_features.sum(-1), torch.ones(3))
        other = build_protein_graph("P2", "AA", [[0, 0, 0], [3, 0, 0]])
        batch = Batch.from_data_list([graph, other])
        self.assertEqual(batch.uniprot_id, ["P1", "P2"])
        torch.testing.assert_close(batch.seq_pos, torch.tensor([0, 1, 2, 0, 1]))
        self.assertTrue(torch.equal(batch.spatial_edge_index[:, -2:], other.spatial_edge_index + 3))
        for original, recovered in zip([graph, other], batch.to_data_list()):
            torch.testing.assert_close(original.edge_index, recovered.edge_index)
            torch.testing.assert_close(original.spatial_edge_index, recovered.spatial_edge_index)

    def test_knn_symmetrization_and_small_graphs(self):
        graph = build_protein_graph("P1", "ACD", [[0, 0, 0], [3, 0, 0], [8, 0, 0]],
                                    spatial_mode="knn", k=1)
        self.assertEqual(set(map(tuple, graph.spatial_edge_index.T.tolist())),
                         {(0, 1), (1, 0), (1, 2), (2, 1)})
        complete = build_protein_graph("P2", "ACD", graph.pos, spatial_mode="knn", k=16)
        self.assertEqual(complete.spatial_edge_index.shape, (2, 6))
        singleton = build_protein_graph("P3", "A", [[0, 0, 0]], spatial_mode="knn")
        self.assertEqual(singleton.edge_index.shape, (2, 0))
        self.assertEqual(singleton.edge_attr.shape, (0, 1))
        self.assertEqual(sinusoidal_encoding(torch.arange(3), dim=5).shape, (3, 5))

    def test_all_backbones_pair_symmetry_and_node_permutation(self):
        graphs, _, (a, b, _) = problem()
        for backbone in ("gcn", "sage", "gat", "gin"):
            with self.subTest(backbone=backbone):
                model = VariationalPPIPredictor(backbone_type=backbone, hidden_dim=16).eval()
                forward = model(a, b)
                reverse = model(b, a)
                torch.testing.assert_close(forward.logits, reverse.logits, rtol=0, atol=0)
                torch.testing.assert_close(model.decode_pairs(forward.b, forward.a),
                                           forward.logits, rtol=0, atol=0)
                sampled = model(a, b, sample=True, generator=torch.Generator().manual_seed(7))
                reverse_sampled = model(b, a, sample=True, generator=torch.Generator().manual_seed(7))
                torch.testing.assert_close(sampled.logits, reverse_sampled.logits, rtol=0, atol=0)
                order = torch.tensor([2, 0, 3, 1])
                original = model(graphs["P1"], graphs["P1"])
                reordered = permute(graphs["P1"], order)
                changed = model(reordered, reordered)
                torch.testing.assert_close(original.fingerprints.mu, changed.fingerprints.mu,
                                           rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(original.reconstruction.features[order],
                                           changed.reconstruction.features, rtol=1e-5, atol=1e-6)

    def test_rigid_motion_invariance(self):
        graphs, _, _ = problem()
        graph = graphs["P1"]
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        transformed = build_protein_graph("P1", graph.sequence,
                                           graph.pos @ rotation + torch.tensor([4., -2., 9.]))
        torch.testing.assert_close(graph.edge_index, transformed.edge_index)
        torch.testing.assert_close(graph.edge_attr, transformed.edge_attr)
        for backbone in ("gcn", "sage", "gat", "gin"):
            model = VariationalPPIPredictor(backbone_type=backbone, hidden_dim=16).eval()
            torch.testing.assert_close(model.encode_proteins(graph).mu,
                                       model.encode_proteins(transformed).mu)

    def test_contacts_are_local_and_target_spatial_not_union(self):
        graphs, _, (a, b, y) = problem()
        model = VariationalPPIPredictor(hidden_dim=16)
        output = model(a, b)
        start = 0
        for pid, pairs, labels in zip(output.fingerprints.uniprot_id,
                                      output.reconstruction.contact_pairs,
                                      output.reconstruction.contact_targets):
            graph = graphs[pid]
            self.assertTrue(((pairs >= start) & (pairs < start + graph.num_nodes)).all())
            self.assertTrue((pairs[0] < pairs[1]).all())
            self.assertEqual(pairs.shape[1], torch.unique(pairs, dim=1).shape[1])
            positives = {tuple(pair) for pair in graph.spatial_edge_index.T.tolist() if pair[0] < pair[1]}
            actual_positive = set(map(tuple, (pairs[:, labels.bool()] - start).T.tolist()))
            actual_negative = set(map(tuple, (pairs[:, ~labels.bool()] - start).T.tolist()))
            self.assertEqual(positives, actual_positive)
            self.assertFalse(positives & actual_negative)
            expected_negatives = min(len(positives), graph.num_nodes * (graph.num_nodes - 1) // 2 - len(positives))
            self.assertEqual(len(actual_negative), expected_negatives)
            start += graph.num_nodes
        losses = joint_loss(output, y, beta=0.02, recon_weight=0.3)
        torch.testing.assert_close(losses["total"], losses["bce"] + 0.02 * losses["kl"]
                                   + 0.3 * (losses["feature"] + losses["contact"]))
        expected_kl = 0.5 * (output.fingerprints.mu.square() + output.fingerprints.logvar.exp()
                             - 1 - output.fingerprints.logvar).sum(-1).mean()
        torch.testing.assert_close(losses["kl"], expected_kl)

    def test_empty_and_complete_contacts_all_backbones(self):
        singleton = build_protein_graph("P1", "A", [[0, 0, 0]])
        empty = build_protein_graph("P2", "AC", [[0, 0, 0], [20, 0, 0]])
        complete = build_protein_graph("P3", "ACD", [[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        a, b, y = collate_graphlet_pairs([(singleton, empty, 0), (complete, singleton, 1)])
        for backbone in ("gcn", "sage", "gat", "gin"):
            model = VariationalPPIPredictor(backbone_type=backbone, hidden_dim=16)
            output = model(a, b)
            self.assertEqual([len(t) for t in output.reconstruction.contact_targets], [0, 1, 3])
            self.assertEqual(output.reconstruction.contact_targets[1].tolist(), [0.0])
            self.assertEqual(output.reconstruction.contact_targets[2].tolist(), [1.0] * 3)
            loss = joint_loss(output, y)["total"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_reconstruction_has_no_encoder_skip_and_reaches_latent(self):
        graphs, _, _ = problem()
        graph = Batch.from_data_list([graphs["P1"]])
        model = VariationalPPIPredictor(hidden_dim=16).eval()
        fp = model.encode_proteins(graph)
        fp.z.retain_grad()
        original = model.reconstruct(graph, fp)
        changed = graph.clone()
        changed.x = torch.randn_like(graph.x)
        reconstructed = model.reconstruct(changed, fp)
        torch.testing.assert_close(original.features, reconstructed.features, rtol=0, atol=0)
        original.features.square().mean().backward()
        self.assertGreater(fp.z.grad.abs().sum().item(), 0)

    def test_uncertainty_reproducible_symmetric_and_restores_modes(self):
        _, _, (a, b, _) = problem()
        model = VariationalPPIPredictor(hidden_dim=16).train()
        model.feature_decoder.eval()  # Preserve mixed submodule modes too.
        result = model.predict_uncertainty(a, b, generator=torch.Generator().manual_seed(8))
        reverse = model.predict_uncertainty(b, a, generator=torch.Generator().manual_seed(8))
        self.assertTrue(model.training)
        self.assertFalse(model.feature_decoder.training)
        for key in ("probability_mean", "probability_std"):
            self.assertEqual(result[key].shape, (3,))
            self.assertFalse(result[key].requires_grad)
            self.assertTrue(torch.isfinite(result[key]).all())
            torch.testing.assert_close(result[key], reverse[key], rtol=0, atol=0)
        self.assertTrue(((result["probability_mean"] >= 0) & (result["probability_mean"] <= 1)).all())
        self.assertGreater(result["probability_std"].sum().item(), 0)
        self.assertTrue((result["sigma_a"] > 0).all())
        with self.assertRaisesRegex(ValueError, "mc_samples"):
            model.predict_uncertainty(a, b, mc_samples=1)

    def test_cache_identity_provenance_and_invalidation(self):
        graphs, _, (a, _, _) = problem()
        model = VariationalPPIPredictor(hidden_dim=16).train()
        records = model.export_fingerprints(a)
        self.assertTrue(model.training)
        self.assertEqual(set(records), {"P1", "P2"})
        record = records["P1"]
        self.assertNotIn("z", record)
        self.assertFalse(record["mu"].requires_grad)
        self.assertEqual(record["mu"].device.type, "cpu")
        repeat = model.export_fingerprints(a)["P1"]
        torch.testing.assert_close(record["mu"], repeat["mu"], rtol=0, atol=0)
        self.assertEqual(record["checkpoint_sha256"], repeat["checkpoint_sha256"])
        with torch.no_grad():
            model.mu_head.bias.add_(1)
        updated = model.export_fingerprints(a)["P1"]
        self.assertNotEqual(record["checkpoint_sha256"], updated["checkpoint_sha256"])
        self.assertEqual(record["graph_sha256"], updated["graph_sha256"])
        graph = graphs["P1"]
        altered = build_protein_graph("P1", graph.sequence, graph.pos + 1)
        new_graph = model.export_fingerprints(altered)["P1"]
        self.assertNotEqual(updated["graph_sha256"], new_graph["graph_sha256"])
        self.assertEqual(updated["checkpoint_sha256"], new_graph["checkpoint_sha256"])

    def test_pdb_adapter_saved_graphs_and_existing_collator(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "P1.pdb"
            write_pdb(path)
            graph = protein_graph_from_pdb("P1", "AC", path)
            self.assertEqual(len(graph.structure_sha256), 64)
            self.assertEqual(graph.residue_features.argmax(-1).tolist(), [0, 1])
            torch.save(graph, directory / "P1.pt")
            pairs = pd.DataFrame({"InteractorA": ["P1"], "InteractorB": ["P1"], "Label": [1]})
            dataset = GraphletPairDataset(pairs, directory, filter_missing=False)
            a, b, y = collate_graphlet_pairs([dataset[0]])
            model = VariationalPPIPredictor(hidden_dim=16)
            output = model(a, b)
            self.assertEqual(output.fingerprints.uniprot_id, ("P1",))
            joint_loss(output, y)["total"].backward()
            with self.assertRaisesRegex(ValueError, "sequence_mismatch"):
                protein_graph_from_pdb("P1", "AA", path)

    def test_external_embeddings_and_invalid_inputs(self):
        graph = build_protein_graph("P1", "AC", [[0, 0, 0], [4, 0, 0]],
                                    residue_features=torch.randn(2, 7), positional_dim=5)
        model = VariationalPPIPredictor(residue_dim=7, positional_dim=5, hidden_dim=16)
        output = model(graph, graph)
        self.assertEqual(output.reconstruction.features.shape, (2, 7))
        for options in ({"coords": [[0, 0, 0]]},
                        {"residue_features": torch.zeros(3, 7)},
                        {"coords": [[float("nan"), 0, 0], [0, 0, 0]]},
                        {"sequence": "AX"}, {"sequence": ""},
                        {"radius": 0}, {"k": 0}, {"spatial_mode": "bad"}):
            args = dict(uniprot_id="P1", sequence="AC", coords=[[0, 0, 0], [4, 0, 0]])
            args.update(options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_protein_graph(**args)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            VariationalPPIPredictor().encode_proteins(graph)
        with self.assertRaisesRegex(ValueError, "backbone"):
            GNNBackbone(36, backbone_type="invalid")
        conflict = graph.clone()
        conflict.x[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            model(graph, conflict)
        legacy = Data(x=torch.zeros(2, 20), edge_index=torch.empty(2, 0, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "legacy"):
            model(legacy, legacy)
        with self.assertRaisesRegex(ValueError, "labels"):
            joint_loss(output, torch.tensor([2.]))
        with self.assertRaisesRegex(ValueError, "weights"):
            joint_loss(output, torch.tensor([1.]), beta=-1)

    def test_per_protein_and_per_residue_embeddings_all_backbones(self):
        # 1. Per-protein embedding mode (e.g. ProtBERT mean-pooled vector per protein)
        prot_dim = 12
        g_prot = {
            "P1": build_protein_graph("P1", "ACDE", [[0, 0, 0], [3, 0, 0], [6, 1, 0], [15, 1, 0]],
                                      protein_embedding=torch.randn(prot_dim)),
            "P2": build_protein_graph("P2", "FGH", [[0, 0, 0], [4, 0, 0], [13, 2, 0]],
                                      protein_embedding=torch.randn(prot_dim)),
        }
        pairs = pd.DataFrame({"InteractorA": ["P1", "P2"], "InteractorB": ["P2", "P1"], "Label": [1, 0]})
        ds_prot = ProteinPairDataset(pairs, g_prot)
        a_p, b_p, y_p = collate_graphlet_pairs([ds_prot[0], ds_prot[1]])
        for backbone in ("gcn", "sage", "gat", "gin"):
            model = VariationalPPIPredictor(
                residue_dim=20, hidden_dim=16, latent_dim=8,
                backbone_type=backbone, protein_embedding_dim=prot_dim,
            )
            out = model(a_p, b_p)
            self.assertEqual(out.logits.shape, (2,))
            loss = joint_loss(out, y_p)["total"]
            loss.backward()
            proj_grads = [p.grad for p in model.protein_proj.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and g.abs().sum().item() > 0 for g in proj_grads))

        # Provenance hash changes if protein_embedding changes
        fp1 = model.export_fingerprints(g_prot["P1"])["P1"]
        altered_p1 = build_protein_graph("P1", "ACDE", g_prot["P1"].pos,
                                         protein_embedding=g_prot["P1"].protein_embedding + 1.0)
        fp2 = model.export_fingerprints(altered_p1)["P1"]
        self.assertNotEqual(fp1["graph_sha256"], fp2["graph_sha256"])

        # 2. Per-residue embedding mode (20-dim one-hot AA + per-residue ProtBERT vector)
        res_emb_dim = 10
        f1 = compose_residue_features("ACDE", torch.randn(4, res_emb_dim), include_onehot=True)
        f2 = compose_residue_features("FGH", torch.randn(3, res_emb_dim), include_onehot=True)
        self.assertEqual(f1.shape, (4, 20 + res_emb_dim))
        g_res = {
            "P1": build_protein_graph("P1", "ACDE", g_prot["P1"].pos, residue_features=f1),
            "P2": build_protein_graph("P2", "FGH", g_prot["P2"].pos, residue_features=f2),
        }
        ds_res = ProteinPairDataset(pairs, g_res)
        a_r, b_r, y_r = collate_graphlet_pairs([ds_res[0], ds_res[1]])
        for backbone in ("gcn", "sage", "gat", "gin"):
            model_r = VariationalPPIPredictor(
                residue_dim=20 + res_emb_dim, hidden_dim=16, latent_dim=8, backbone_type=backbone,
            )
            out_r = model_r(a_r, b_r)
            self.assertEqual(out_r.reconstruction.features.shape, (7, 20 + res_emb_dim))
            joint_loss(out_r, y_r)["total"].backward()


if __name__ == "__main__":
    unittest.main()

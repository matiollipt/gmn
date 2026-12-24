"""Offline checks for analytical definitions and explanation interventions.

Run with uv run --group notebooks python -m unittest discover -s tests -v.
"""

import unittest

import numpy as np
import pandas as pd
import torch

from gmn.variational_ppi import VariationalPPIPredictor, build_protein_graph
from notebooks.gmn_analysis import (
    graph_stats, input_saliency, mask_residues, pair_logit, permute_graph,
    perturb_graph, positive_network, split_summary,
)


class NotebookAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.a = build_protein_graph(
            "A", "ACDE", [[0, 0, 0], [12, 0, 0], [2, 0, 0], [17, 0, 0]],
            protein_embedding=torch.ones(8),
        )
        self.b = build_protein_graph(
            "B", "FGH", [[0, 0, 0], [3, 0, 0], [9, 0, 0]],
            protein_embedding=torch.arange(8).float(),
        )

    def test_pair_counts_and_network_exclude_negative_edges(self):
        frame = pd.DataFrame({"InteractorA": ["A", "B", "C"],
                              "InteractorB": ["B", "A", "D"], "Label": [1, 0, 0]})
        summary = split_summary({"test": frame}).loc["test"]
        self.assertEqual(summary.proteins, 4)
        self.assertEqual(summary.unique_pairs, 2)
        self.assertEqual(summary.duplicate_rows, 1)
        self.assertEqual(summary.conflicting_pair_labels, 1)
        self.assertAlmostEqual(summary.positive_negative_ratio, .5)
        network = positive_network(frame)
        self.assertEqual(set(network.edges), {("A", "B")})
        self.assertEqual(network.degree("C"), 0)

    def test_graph_counts_are_undirected_and_rebuild_attributes_match_edges(self):
        self.assertEqual(graph_stats(self.a)["spatial_contacts"], 2)
        for design in ["radius_6", "radius_10", "knn_8", "sequence_only", "spatial_only"]:
            changed = perturb_graph(self.a, design)
            with self.subTest(design=design):
                edges = changed.edge_index
                self.assertEqual(edges.shape[1] % 2, 0)
                self.assertEqual(graph_stats(changed)["union_edges"], edges.shape[1] // 2)
                torch.testing.assert_close(changed.edge_attr[:, 0],
                    (changed.pos[edges[0]] - changed.pos[edges[1]]).norm(dim=-1))
                self.assertEqual(set(map(tuple, edges.T.tolist())), set(map(tuple, edges.flip(0).T.tolist())))
        seq = perturb_graph(self.a, "sequence_only")
        self.assertEqual(graph_stats(seq)["union_edges"], self.a.num_nodes - 1)
        self.assertFalse(seq.spatial_edge_index.numel())

    def test_masks_leave_original_and_nonmasked_modalities_intact(self):
        for design in ["zero_aa", "zero_pe", "zero_embedding"]:
            before = self.a.clone()
            changed = perturb_graph(self.a, design)
            torch.testing.assert_close(self.a.x, before.x)
            torch.testing.assert_close(self.a.protein_embedding, before.protein_embedding)
            torch.testing.assert_close(changed.edge_index, self.a.edge_index)
        masked = mask_residues(self.a, np.array([0, 2]))
        self.assertEqual(float(masked.x[[0, 2], :20].abs().sum()), 0.)
        torch.testing.assert_close(masked.x[:, 20:], self.a.x[:, 20:])
        torch.testing.assert_close(masked.protein_embedding, self.a.protein_embedding)
        self.assertEqual(float(self.a.residue_features.sum()), 4.)

    def test_explanations_and_permutation_for_every_backbone(self):
        for name in ["gcn", "sage", "gat", "gin"]:
            with self.subTest(backbone=name):
                model = VariationalPPIPredictor(backbone_type=name, protein_embedding_dim=8,
                    hidden_dim=8, latent_dim=4, dropout=0).eval()
                original = pair_logit(model, self.a, self.b)
                torch.testing.assert_close(original, pair_logit(model, self.b, self.a))
                torch.testing.assert_close(original, pair_logit(model, permute_graph(self.a), permute_graph(self.b)))
                residues, groups = input_saliency(model, self.a, self.b)
                self.assertEqual([len(v) for v in residues], [4, 3])
                self.assertTrue(all(np.isfinite(v).all() and (v >= 0).all() for v in residues))
                self.assertTrue(all(np.isfinite(v) and v >= 0 for v in groups.values()))
                self.assertGreater(sum(groups.values()), 0)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertFalse(self.a.x.requires_grad)


if __name__ == "__main__":
    unittest.main()

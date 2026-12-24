"""Prevent the all-zero graphlet features that pin BCE near log(2)."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch_geometric.data import Data

from gmn.datasets import GraphletLoader, prepare_graphlets


class GraphletPreflightTests(unittest.TestCase):
    def test_rebuilds_stale_zero_features_from_pdb(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, pdbs, output = (root / name for name in ("source", "pdbs", "output"))
            source.mkdir()
            pdbs.mkdir()
            torch.save(Data(x=torch.zeros((2, 20)), edge_index=torch.tensor([[0, 1], [1, 0]])),
                       source / "P1.pt")
            lines = []
            for i, (residue, x) in enumerate((("ALA", 0.0), ("CYS", 3.8)), 1):
                lines.append(f"ATOM  {i:5d}  CA  {residue} A{i:4d}    "
                             f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{80.0:6.2f}           C\n")
            (pdbs / "P1.pdb").write_text("".join(lines) + "END\n")
            with self.assertRaisesRegex(ValueError, "one-hot"):
                GraphletLoader(source)("P1")
            report = prepare_graphlets(["P1"], output, source_dir=source, pdb_dir=pdbs)
            self.assertEqual(report["rebuilt"], 1)
            graph = GraphletLoader(output)("P1")
            self.assertEqual(graph.x.shape, (2, 20))
            torch.testing.assert_close(graph.x.sum(dim=1), torch.ones(2))


if __name__ == "__main__":
    unittest.main()

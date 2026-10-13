"""Checkpoint 1 regression tests, runnable with stdlib unittest."""
import json
import importlib.metadata
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

import pandas as pd

from gmn.baseline import build_registry, select_sample, validate_structure, digest, verify_audit, VERSION
import gmn.baseline as baseline


def pdb(path, names=("ALA", "CYS"), chains=("A", "A"), ca=True):
    lines = []
    for i, (name, chain) in enumerate(zip(names, chains), 1):
        atom = "CA" if ca or i == 1 else "N"
        lines.append(f"ATOM  {i:5d} {atom:^4s} {name:3s} {chain}{i:4d}    {i*3.0:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{80.:6.2f}           C  \n")
    path.write_text("".join(lines) + "END\n")


class BaselineTests(unittest.TestCase):
    def test_incomplete_retrieval_cannot_freeze_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "audit_manifest.json").write_text(json.dumps({"retrieval_complete": False}))
            eligibility = pd.DataFrame([dict(uniprot_id=f"{s}1", split=s, eligible=True) for s in ["train", "val", "test"]])
            with patch.object(baseline, "verify_audit", return_value=eligibility), patch.object(baseline, "make_figures"):
                with self.assertRaisesRegex(ValueError, "Retrieval incomplete"):
                    baseline.sample(SimpleNamespace(count=1000, seed=42), run)
            self.assertTrue((run / "preview_registry.csv").exists())
            self.assertFalse((run / "sample_manifest.json").exists())
            self.assertFalse((run / "selected_registry.csv").exists())

    def test_downloader_rate_limit_stops_and_receipt_matches(self):
        import gmn.pdb_utils as utils
        with tempfile.TemporaryDirectory() as directory:
            session = Mock()
            session.get.return_value = Mock(status_code=429, headers={"Retry-After": "60"})
            with patch.object(utils._download_sessions, "session", session, create=True):
                with self.assertRaises(utils.AlphaFoldRateLimitError) as error:
                    utils.download_alphafold("P1", Path(directory))
                self.assertEqual(error.exception.retry_after, "60")
                self.assertEqual(session.get.call_count, 1)
                session.get.return_value = Mock(status_code=200, content=b"example PDB\n")
                path = utils.download_alphafold("P1", Path(directory))
                receipt = json.loads(path.with_suffix(".provenance.json").read_text())
                self.assertEqual(receipt["sha256"], digest(path))
                self.assertEqual(receipt["version"], "6")
                session.reset_mock()
                utils.download_alphafold("P1", Path(directory))
                session.get.assert_not_called()

    def test_registry_conflicts_and_references(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            pd.DataFrame([dict(InteractorA="P1", InteractorB="P2", SequenceA="AC", SequenceB="AA", Label=1),
                          dict(InteractorA="P2", InteractorB="P1", SequenceA="AC", SequenceB="AC", Label=0)]).to_csv(path, index=False)
            registry, refs, conflicts = build_registry({"train": path})
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(len(refs), 4)
            self.assertEqual(set(refs.pair_row), {1, 2})
            self.assertEqual(set(registry.source_csv_sha256), {digest(path)})
            self.assertEqual(list(registry.participation), [2, 2])

    def test_missing_length_and_sequence_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "P1.pdb"
            self.assertEqual(validate_structure(path, "AC")["exclusion_reason"], "missing_structure")
            self.assertEqual(validate_structure(path, "A" * 1501)["exclusion_reason"], "sequence_length_outside_1_1500")
            pdb(path)
            valid = validate_structure(path, "AC")
            self.assertTrue(valid["eligible"])
            self.assertEqual(valid["coverage"], 1)
            self.assertEqual(valid["mean_plddt"], 80)
            self.assertEqual(validate_structure(path, "AA")["exclusion_reason"], "sequence_mismatch")
            pdb(path, ca=False)
            self.assertEqual(validate_structure(path, "AC")["exclusion_reason"], "missing_ca")
            pdb(path, chains=("A", "B"))
            self.assertEqual(validate_structure(path, "AC")["exclusion_reason"], "not_one_chain")

    def test_sampling_identity_shortfall_and_order_invariance(self):
        df = pd.DataFrame([dict(uniprot_id=f"{split}{i}", split=split, eligible=i < 12)
                           for split in ["train", "val", "test"] for i in range(15)])
        selected, summary = select_sample(df, 10, 42)
        other, _ = select_sample(df.sample(frac=1, random_state=7), 10, 42)
        pd.testing.assert_frame_equal(selected, other)
        self.assertEqual(len(selected), 30)
        self.assertTrue(selected.uniprot_id.is_unique)
        for row in selected.itertuples():
            self.assertEqual(df.set_index("uniprot_id").loc[row.uniprot_id, "split"], row.split)
            self.assertEqual(selected.iloc[row.embedding_row].uniprot_id, row.uniprot_id)
        _, short = select_sample(df, 1000, 42)
        self.assertEqual(short["val"]["shortfall"], 988)

    def test_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for name in ["source.csv", "registry.csv", "pair_references.csv"]:
                (run / name).write_text("unchanged\n")
            pd.DataFrame([dict(eligible=False)]).to_csv(run / "eligibility.csv", index=False)
            manifest = dict(version=VERSION, sources={"train": {"path": str(run / "source.csv"), "sha256": digest(run / "source.csv")}},
                            registry_sha256=digest(run / "registry.csv"), eligibility_sha256=digest(run / "eligibility.csv"),
                            pair_references_sha256=digest(run / "pair_references.csv"))
            manifest["implementation_sha256"] = digest(baseline.__file__)
            manifest["downloader_sha256"] = digest(Path(baseline.__file__).with_name("pdb_utils.py"))
            manifest["dependencies"] = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "biopython"]}
            (run / "audit_manifest.json").write_text(json.dumps(manifest))
            verify_audit(run)
            (run / "source.csv").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "Source CSV changed"):
                verify_audit(run)

    def test_ten_per_split_audit_and_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            structures = root / "structures"
            structures.mkdir()
            splits = {}
            for split in ["train", "val", "test"]:
                rows = []
                for i in range(0, 12, 2):
                    a, b = f"{split}{i}", f"{split}{i+1}"
                    pdb(structures / f"{a}.pdb")
                    pdb(structures / f"{b}.pdb")
                    rows.append(dict(InteractorA=a, InteractorB=b, SequenceA="AC", SequenceB="AC", Label=1))
                splits[split] = root / f"{split}.csv"
                pd.DataFrame(rows).to_csv(splits[split], index=False)
            with patch.object(baseline, "SPLITS", splits), patch.object(baseline, "BASELINE_DIR", root / "output"), patch.object(baseline, "make_figures"):
                args = ["--run-id", "smoke", "--structure-dir", str(structures), "--count", "10"]
                baseline.main(["--stage", "audit", *args])
                baseline.main(["--stage", "sample", *args])
                baseline.main(["--stage", "sample", *args])
                run = root / "output" / "smoke"
                selected = pd.read_csv(run / "selected_registry.csv")
                self.assertEqual(selected.groupby("split").size().to_dict(), {"train": 10, "val": 10, "test": 10})
                self.assertTrue(selected.eligible.all())
                manifest = json.loads((run / "sample_manifest.json").read_text())
                self.assertEqual(manifest["selected_sha256"], digest(run / "selected_registry.csv"))
                pdb(structures / f"{selected.iloc[0].uniprot_id}.pdb", names=("ALA", "ALA"))
                with self.assertRaisesRegex(ValueError, "Structure changed"):
                    verify_audit(run)


if __name__ == "__main__":
    unittest.main()

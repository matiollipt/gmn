"""Deterministic split sampling checks on small local fixtures."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from gmn.experiment_sampling import sample_splits


class ExperimentSamplingTests(unittest.TestCase):
    def test_stratified_sample_is_order_independent_and_split_preserving(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frames = {}
            for split in ("train", "val", "test"):
                frames[split] = pd.DataFrame({
                    "InteractorA": [f"{split}A{i}" for i in range(20)],
                    "InteractorB": [f"{split}B{i}" for i in range(20)],
                    "Label": [i % 2 for i in range(20)],
                })
            paths = {name: root / f"{name}.csv" for name in frames}
            for name, frame in frames.items():
                frame.to_csv(paths[name], index=False)
            first, report = sample_splits(paths, fraction=0.2, seed=7)
            self.assertEqual(report["pair_overlap"], {"train:val": 0, "train:test": 0, "val:test": 0})
            for name in frames:
                self.assertEqual(first[name].Label.value_counts().to_dict(), {0: 2, 1: 2})
                frames[name].sample(frac=1, random_state=5).to_csv(paths[name], index=False)
            second, _ = sample_splits(paths, fraction=0.2, seed=7)
            for name in frames:
                pd.testing.assert_frame_equal(first[name], second[name])


if __name__ == "__main__":
    unittest.main()

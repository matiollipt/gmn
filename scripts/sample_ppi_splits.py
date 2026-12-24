"""Write a deterministic stratified sample without changing the canonical data."""

import json

from gmn.experiment_sampling import DUAL_QUICK_DIR, write_common_cached_sample, write_quick_sample, write_sample


if __name__ == "__main__":
    print(json.dumps({"ten_percent": write_sample(),
                      "common_cached": write_common_cached_sample(),
                      "quick": write_quick_sample(),
                      "dual_stream_quick": write_quick_sample(DUAL_QUICK_DIR, max_pairs_per_split=16)}, indent=2))

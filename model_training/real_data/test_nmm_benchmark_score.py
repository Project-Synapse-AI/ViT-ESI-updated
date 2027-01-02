"""The scorer must rebuild the committed EEG inputs exactly, and refuse anything else. Runs no model."""
from pathlib import Path
import unittest

from threadpoolctl import threadpool_limits

from model_training.real_data.nmm_benchmark import HERE, ROOT, Benchmark
from model_training.real_data.nmm_benchmark_score import checked_inputs, frozen_hashes

CASES = HERE / "m3_cases"
CACHE = ROOT / "model_training/results/m3-inputs/cache"
DEEPSIF = Path("D:/dev/fyp/DeepSIF")
KEY = ("s877r5", "single_10")  # Its bg5, 10 dB input changes in one value when built with one BLAS thread.


@unittest.skipUnless((CACHE / "windows.npy").is_file() and DEEPSIF.is_dir(), "Needs the local M3 windows")
class CheckedInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b, cls.frozen = Benchmark(DEEPSIF, CACHE, CASES / "manifest.json"), frozen_hashes(CASES)

    def test_thread_sensitive_case_matches_after_a_scored_case(self):
        with threadpool_limits(1):  # what scoring the previous case does
            pass
        self.assertEqual(len(checked_inputs(self.b, self.frozen, *KEY)[1]), 12)

    def test_wrong_hash_stops(self):
        wrong = self.frozen.copy()
        wrong.loc[(*KEY, "none", wrong.loc[KEY].index[0][1])] = "0" * 64
        with self.assertRaisesRegex(ValueError, "differs from the committed hash"):
            checked_inputs(self.b, wrong, *KEY)


if __name__ == "__main__":
    unittest.main()

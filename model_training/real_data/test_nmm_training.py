"""Checks of the NMM training data. Uses the built library, so run `nmm_training build` first.

    NMM_LIBRARY=DIR SEREEGA_FOLDER=.../simu/train8k_s0 python -m unittest model_training.real_data.test_nmm_training
"""
from collections import Counter
from copy import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components
import torch
from torch.utils.data import DataLoader

from model_training.real_data import nmm_training as t
from model_training.real_data.nmm_benchmark import CONDITIONS, ROOT, Benchmark, adjacency_matrix

LIBRARY, SEREEGA = os.environ.get("NMM_LIBRARY"), os.environ.get("SEREEGA_FOLDER")


def reserved_foci():
    plan, m3 = json.loads(t.PLAN.read_bytes()), json.loads(t.M3_PLAN.read_bytes())
    m4 = {f for foci, s in zip(plan["tasks"], plan["splits"]) for f, n in zip(foci, s) if n == "m4"}
    return {f for foci in m3["tasks"] for f in foci}, set(m3["excluded"]), m4


class Split(unittest.TestCase):
    def test_no_test_focus_is_allowed(self):
        allowed, (m3, development, m4) = t.allowed_foci(), reserved_foci()
        self.assertEqual((len(m3), len(development), len(m4), len(allowed)), (240, 12, 120, 272))
        self.assertFalse(set(allowed) & (m3 | development | m4))

    def test_m4_archive_is_refused(self):
        plan = json.loads(t.PLAN.read_bytes())
        task = next(i for i, s in enumerate(plan["splits"]) if "m4" in s)
        with self.assertRaisesRegex(ValueError, "test focus"):  # before the file is opened
            t.build_archive((task, Path("does-not-exist"), "", "", {}, Path("does-not-exist")))

    def test_m4_split_is_refused(self):
        with self.assertRaises(ValueError):
            t.Library("anywhere", "m4")


@unittest.skipUnless(LIBRARY, "Set NMM_LIBRARY")
class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val = t.Library(LIBRARY, "train"), t.Library(LIBRARY, "validation")

    def test_an_index_with_a_test_focus_is_refused(self):
        source = self.train.paths[self.train.foci[0]].with_name("index.json")
        for group in reserved_foci():
            for split in t.SPLITS:
                with TemporaryDirectory() as folder:
                    (Path(folder) / "task-000").mkdir()
                    index = json.loads(source.read_text())
                    index["units"] = {str(min(group)): dict(next(iter(index["units"].values())), split=split)}
                    (Path(folder) / "task-000/index.json").write_text(json.dumps(index))
                    with self.assertRaisesRegex(ValueError, "not a"):
                        t.Library(folder, split)

    def test_split_by_focus_and_window(self):
        self.assertFalse(set(self.train.foci) & set(self.val.foci))
        digests = [{w["digest"] for u in lib.units.values() for w in u["windows"]} for lib in (self.train, self.val)]
        self.assertFalse(digests[0] & digests[1])

    def test_banks_are_500_samples_by_994_regions_with_the_spike_at_the_focus(self):
        for lib in (self.train, self.val):
            for focus in lib.foci:
                for w in lib.units[focus]["windows"]:
                    bank = lib.bank(focus, w["row"])
                    self.assertEqual((bank.shape, bank.dtype), ((500, 994), np.float32))
                    self.assertEqual(int(np.argmax(bank[:, focus])), w["peak"])
                    self.assertEqual(int(np.argmax(bank.max(0))), focus)

    def test_patches(self):
        adjacency, sizes = adjacency_matrix(), []
        for lib in (self.train, self.val):
            for focus, unit in lib.units.items():
                self.assertGreaterEqual(len(unit["patches"]), 10)
                for q in unit["patches"][:5]:
                    self.assertTrue(q[0] == focus and len(set(q)) == len(q) and 0 <= min(q) and max(q) < 994)
                    self.assertEqual(connected_components(adjacency[np.ix_(q, q)], directed=False, return_labels=False), 1)
                    sizes.append(len(q))
        self.assertTrue(11 <= min(sizes) and max(sizes) <= 70)

    def test_region_and_sensor_order(self):
        """A pure source must reach the sensors through the leadfield's own rows and columns, strongest near the focus."""
        gain = loadmat(ROOT / "anatomy/leadfield_75_20k.mat")["fwd"]
        cases = t.TrainingCases(self.train, 0)
        for k in range(40):
            case, _, _ = cases.draw(k)
            built = self.train.assemble(**case)
            clean, source = self.train.pair(built | dict(noise=np.full((75, 500), 1e-12, np.float32)), "none", 200)
            expected = gain @ source.numpy().astype(np.float64)
            np.testing.assert_allclose(clean, expected, atol=1e-5)
            self.assertEqual(set(np.flatnonzero(source.numpy().any(1))), set(built["truth"].tolist()))
            first = built["sources"][0]
            self.assertEqual(int(np.argmax(source[:, first["peak"]] / 1 * torch.isin(torch.arange(994), torch.tensor(first["patch"])))), first["center"])

    def test_same_input_as_the_benchmark(self):
        """Built from one training window, `Benchmark.case` and this loader must agree byte for byte."""
        focus = self.train.foci[0]
        unit = self.train.units[focus]
        window, patch = unit["windows"][0], unit["patches"][0]
        b = Benchmark.__new__(Benchmark)
        b.m = self.train.m | dict(conditions=CONDITIONS, units={str(focus): dict(patches=[patch], scale=1.0)})
        b.gain, b.distances, b.row = self.train.gain, self.train.distances, {window["digest"]: 0}
        b.banks = self.train.bank(focus, window["row"])[None]
        b.cases = {"x": dict(sample_id="x", foci=[focus], replicate=0, windows=[window["digest"]], peak=window["peak"], noise_seed=5)}
        theirs = b.case("x", "single_grown")
        ours = self.train.assemble([focus], [window], [patch], [window["peak"]], [1.0], theirs["noise"])
        for background in t.BACKGROUND_DB:
            for snr in t.SNR_DB:
                eeg, _ = self.train.pair(ours, background, snr)
                self.assertEqual(eeg.numpy().tobytes(), b.eeg(theirs, background, snr).tobytes())

    def test_levels_shapes_and_scaling(self):
        cases, seen = t.TrainingCases(self.train, 0), Counter()
        for k in range(200):
            case, background, snr = cases.draw(k)
            built = self.train.assemble(**case)
            fg, bg, noise = self.train.parts(built, background, snr)
            self.assertAlmostEqual(20 * np.log10(np.linalg.norm(fg) / np.linalg.norm(noise)), snr, places=2)
            if background != "none":
                live = built["live"]
                self.assertAlmostEqual(20 * np.log10(np.linalg.norm(fg[:, live]) / np.linalg.norm(bg[:, live])), t.BACKGROUND_DB[background], places=2)
            eeg, source = cases[k]
            self.assertEqual((eeg.shape, source.shape, eeg.dtype, source.dtype), ((75, 500), (994, 500), torch.float32, torch.float32))
            self.assertTrue(torch.isfinite(eeg).all() and torch.isfinite(source).all())
            self.assertAlmostEqual(float(eeg.abs().max()), 1, places=6)
            seen[len(case["foci"])] += 1
            seen[background] += 1
            seen[snr] += 1
        self.assertGreater(min(seen.values()), 30)

    def test_foci_are_used_equally(self):
        cases = t.TrainingCases(self.train, 0)
        n = len(self.train.foci)
        self.assertEqual(set(Counter(cases.draw(k)[0]["foci"][0] for k in range(3 * n)).values()), {3})
        keys = t.ValidationCases(self.val).keys
        self.assertEqual(set(Counter(f for f, *_ in keys).values()), {72})

    def test_flips_turn_eeg_and_source_together_and_change_nothing_else(self):
        plain, flipped = t.TrainingCases(self.train, 0), t.TrainingCases(self.train, 0, flips=True)
        turned = 0
        for k in range(60):
            (a, b), (c, d) = plain[k], flipped[k]
            sign = 1 if torch.equal(a, c) else -1
            self.assertTrue(torch.equal(a, sign * c) and torch.equal(b, sign * d))
            turned += sign < 0
        self.assertTrue(15 <= turned <= 45)

    def test_cases_do_not_depend_on_workers_and_change_each_epoch(self):
        def first_batches(workers):
            data = t.TrainingCases(self.train, 0, size=8)
            loader = DataLoader(data, batch_size=4, sampler=t.Epochs(8), num_workers=workers, persistent_workers=bool(workers))
            return [torch.cat([x for x, _ in loader]) for _ in range(2)]

        one, many = first_batches(0), first_batches(2)
        self.assertTrue(torch.equal(one[0], many[0]) and torch.equal(one[1], many[1]))
        self.assertFalse(torch.equal(one[0], one[1]))
        self.assertFalse(torch.equal(t.TrainingCases(self.train, 0)[0][0], t.TrainingCases(self.train, 1)[0][0]))


@unittest.skipUnless(SEREEGA, "Set SEREEGA_FOLDER")
class Control(unittest.TestCase):
    def test_original_training_cases_only_repeatable_and_flipped_together(self):
        from model_training.real_data.finetune_nmm import SereegaCases

        plain = SereegaCases(SEREEGA, 0)
        flipped = copy(plain)
        flipped.flips = True
        self.assertEqual((len(plain), len(set(plain.indices))), (6000, 6000))
        turned = 0
        for k in range(5990, 6030):  # across an epoch border
            (a, b), (c, d) = plain[k], flipped[k]
            self.assertTrue(torch.equal(a, plain[k][0]))
            self.assertEqual((a.shape, b.shape, a.dtype), ((75, 500), (994, 500), torch.float32))
            sign = 1 if torch.equal(a, c) else -1
            self.assertTrue(torch.equal(a, sign * c) and torch.equal(b, sign * d))
            turned += sign < 0
        self.assertTrue(8 <= turned <= 32)


if __name__ == "__main__":
    unittest.main()

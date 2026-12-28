"""The M4 rule in code. Uses no simulation, no model and no M4 file."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model_training.real_data import m4_inputs, validation_ap as v
from model_training.real_data.nmm_training import allowed_foci

SIX, THREE = (6, False), (3, True)


def run(arm, seed, depth=6, flips=False, **more):
    return dict(arm=arm, seed=seed, depth=depth, flips=flips, smoke=False, checkpoint_sha256="x", epochs=30, epochs_completed=30,
                learning_rate=1e-4, cases=6000, batch_size=8, library={}, validation_foci=[1]) | more


MAIN_RUNS = {f"{a}{s}": run(a, s) for a in ("nmm", "sereega") for s in (0, 1)}
SECOND = {f"3{a}": run(a, 0, 3, True) for a in ("nmm", "sereega")}


class Rule(unittest.TestCase):
    def test_every_row_of_the_table(self):
        self.assertEqual(v.decision({SIX: .01, THREE: .01}), "Open M4 for 6L and 3L")
        for difference in ({SIX: .01, THREE: -.01}, {SIX: .01, THREE: 0}, {SIX: .01}):
            self.assertEqual(v.decision(difference), "Open M4 for 6L only")
        self.assertTrue(v.decision({SIX: 0, THREE: .01}).startswith("M4 stays closed. 3L alone needs"))
        for difference in ({SIX: -.01}, {SIX: 0}, {SIX: -.01, THREE: -.01}):
            self.assertEqual(v.decision(difference), "M4 stays closed")

    def test_only_the_complete_plan_is_read(self):
        self.assertEqual(set(v.grouped(MAIN_RUNS)), {SIX})
        self.assertEqual(set(v.grouped(MAIN_RUNS | SECOND)), {SIX, THREE})
        bad = [{k: r for k, r in MAIN_RUNS.items() if k != "nmm1"}, SECOND, MAIN_RUNS | {"3nmm": SECOND["3nmm"]},
               MAIN_RUNS | {"extra": run("nmm", 2)}, MAIN_RUNS | {"nmm1": run("nmm", 0)}, MAIN_RUNS | {"nmm1": run("nmm", 1, learning_rate=3e-4)},
               MAIN_RUNS | {"nmm1": run("nmm", 1, epochs_completed=12)}, MAIN_RUNS | {"nmm1": run("nmm", 1, smoke=True)}]
        for runs in bad:
            with self.assertRaises(ValueError):
                v.grouped(runs)

    def test_m4_needs_the_recorded_approval(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plan.md"
            for title, allowed in (("# Plan, NOT APPROVED", False), ("# Plan", False), ("# Plan, APPROVED 29 December 2026", True)):
                path.write_text(title + "\ntext", encoding="utf-8")
                if allowed:
                    m4_inputs.require_approval(path)
                else:
                    with self.assertRaises(SystemExit):
                        m4_inputs.require_approval(path)

    def test_m4_foci_are_separate(self):
        tasks = m4_inputs.m4_tasks()
        self.assertEqual((len(tasks), len({f for t in tasks.values() for f in t} & set(allowed_foci()))), (30, 0))

    def test_a_focus_without_a_scale_gets_the_median(self):
        known = {1: .5, 2: 1., 3: 1.9}
        self.assertEqual(m4_inputs.complete_scales(known, [1, 993]), (known | {993: 1.}, [993]))


if __name__ == "__main__":
    unittest.main()

"""Check m3_fetch on the real M1 archive and on deliberately broken copies.

    python -m unittest model_training.real_data.nmm_pilot.test_m3_fetch
"""
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import savemat

from model_training.real_data.nmm_pilot import m3_fetch

M1 = m3_fetch.ROOT / "model_training/results/nmm-m1-20261222-a/verified"


def listing(run):
    """What the bucket listing would say, using the manifests for raw files that were never downloaded."""
    sizes = {p.relative_to(run).as_posix(): p.stat().st_size for p in run.rglob("*") if p.is_file() and p.name != "listing.json"}
    for done in run.rglob("complete.json"):
        for f in json.loads(done.read_text())["files"]:
            sizes[(done.parent / f["file"]).relative_to(run).as_posix()] = f["bytes"]
    return sizes


@unittest.skipUnless(M1.is_dir(), "Needs the local M1 results")
class M3FetchTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dest = Path(self.folder.name)
        self.plan = dict(master_seed=809164922, conditions=[0, 1, 2], count=1, excluded=[], tasks=[[0]])
        self.task = self.add("run")

    def add(self, run, task=0):
        target = self.dest / run / f"task-{task:03d}"
        shutil.copytree(M1, target)
        return target

    def check(self, runs=("run",), minutes=None):
        for run in runs:
            path = self.dest / run / "listing.json"
            if not path.exists():
                path.write_text(json.dumps(listing(path.parent)))
        with contextlib.redirect_stdout(io.StringIO()):
            return m3_fetch.check(self.plan, runs, self.dest, set(range(len(self.plan["tasks"]))), workers=1, minutes=minutes)

    def fails(self, text, **kwargs):
        _, problems = self.check(**kwargs)
        self.assertTrue(any(text in p for p in problems), problems)

    def rewrite(self, change):
        """Rebuild the archive with a consistent outer hash, so only the inner checks can notice."""
        archive = self.task / "results.tar.gz"
        with tarfile.open(archive) as tar:
            files = {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}
        change(files)
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        (self.task / "results.sha256").write_text(m3_fetch.digest(archive))

    def test_good_archive(self):
        accepted, problems = self.check()
        self.assertEqual(problems, [])
        self.assertEqual(accepted[0]["yields"], [dict(task=0, run="run", focus=0, accepted=5, usable=2)])

    def test_exit_code(self):
        (self.task / "exit-code.txt").write_text("1")
        self.fails("exit code 1")

    def test_corrupt_archive(self):
        data = bytearray((self.task / "results.tar.gz").read_bytes())
        data[len(data) // 2] ^= 1
        (self.task / "results.tar.gz").write_bytes(data)
        self.fails("verified successful archive")

    def test_changed_clip(self):
        name = "./a0/source/nmm_fresh/a0/nmm_2.mat"
        self.rewrite(lambda f: f.update({name: f[name][:-1] + bytes([f[name][-1] ^ 1])}))
        self.fails("Invalid clip hash")

    def test_extra_clip(self):
        self.rewrite(lambda f: f.update({"./a0/source/nmm_fresh/a0/nmm_9.mat": b"x"}))
        self.fails("clip list differs")

    def test_non_finite_clip_with_matching_hashes(self):
        def change(files):
            bad = io.BytesIO()
            savemat(bad, {"data": np.full((500, 994), np.nan, np.float32)})
            files["./a0/source/nmm_fresh/a0/nmm_2.mat"] = bad.getvalue()
            summary = json.loads(files["./summary.json"])
            clip = next(c for c in summary["records"][0]["clips"] if c["path"].endswith("nmm_2.mat"))
            clip["sha256"] = sha256(bad.getvalue()).hexdigest()
            files["./summary.json"] = json.dumps(summary).encode()
            files["./a0/manifest.json"] = json.dumps(summary["records"][0]).encode()
            (self.task / "summary.json").write_bytes(files["./summary.json"])
        self.rewrite(change)
        _, problems = self.check()
        self.assertEqual(len(problems), 1)
        self.assertNotIn("hash", problems[0])

    def test_wrong_seed(self):
        self.plan["master_seed"] += 1
        self.fails("wrong seeds")

    def test_wrong_focus(self):
        self.plan["tasks"] = [[1]]
        self.fails("foci [0], plan [1]")

    def test_unplanned_condition(self):
        self.plan["conditions"] = [0]
        self.fails("wrong seeds")

    def test_missing_checkpoint(self):
        (self.task / "checkpoints/a0/condition-1/complete.json").unlink()
        self.fails("condition-1 is incomplete")

    def test_raw_file_size(self):
        sizes = listing(self.dest / "run")
        name = next(n for n in sizes if n.endswith("mean_iter_0_a_iter_0_3.mat"))
        sizes[name] -= 1
        (self.dest / "run/listing.json").write_text(json.dumps(sizes))
        self.fails("stored size of condition-0/mean_iter_0_a_iter_0_3.mat")

    def test_missing_task(self):
        self.plan.update(tasks=[[0], [5]], count=2)
        self.fails("task 1: missing")

    def test_task_outside_plan(self):
        self.add("run", 7)
        self.fails("task-007: not in the plan")

    def test_two_successes(self):
        self.add("again")
        self.fails("more than one successful run", runs=("run", "again"))

    def test_good_retry_replaces_failure(self):
        (self.task / "exit-code.txt").write_text("1")
        self.add("retry")
        accepted, problems = self.check(("run", "retry"))
        self.assertEqual((problems, accepted[0]["run"]), ([], "retry"))

    def test_repeated_focus_in_plan(self):
        self.plan.update(tasks=[[0], [0]], count=2)
        with self.assertRaises(ValueError):
            self.check()

    def test_same_clip_under_two_foci(self):
        self.plan.update(tasks=[[0], [5]], count=2)
        original = m3_fetch.ProcessPoolExecutor

        class Fake:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def map(self, _, jobs):
                return [(t, "run", [], ({("same",)}, {"clip": f}, "x"), "") for t, f in ((0, 0), (1, 5))]
        m3_fetch.ProcessPoolExecutor = Fake
        self.addCleanup(setattr, m3_fetch, "ProcessPoolExecutor", original)
        self.fails("Same clip under foci 0 and 5")

    def test_saved_pass_is_reused_until_a_file_changes(self):
        full = self.check()
        self.assertEqual(self.check(minutes=5), full)
        saved = next((self.dest / "checked").glob("*.pkl"))
        written = saved.stat().st_mtime_ns
        self.assertEqual(self.check(minutes=5), full)
        self.assertEqual(saved.stat().st_mtime_ns, written)
        archive = self.task / "results.tar.gz"
        data = bytearray(archive.read_bytes())
        data[len(data) // 2] ^= 1
        archive.write_bytes(data)
        self.assertTrue(self.check(minutes=5)[1])

    def test_saved_pass_is_dropped_when_the_listing_changes(self):
        self.assertEqual(self.check(minutes=5)[1], [])
        path = self.dest / "run/listing.json"
        sizes = json.loads(path.read_text())
        raw = next(n for n in sizes if n.endswith(".mat"))
        path.write_text(json.dumps(sizes | {raw: sizes[raw] + 1}))
        self.assertTrue(any("stored size" in p for p in self.check(minutes=5)[1]))

    def test_failure_is_not_saved(self):
        (self.task / "exit-code.txt").write_text("1")
        self.assertTrue(self.check(minutes=5)[1])
        self.assertFalse((self.dest / "checked").exists())

    def test_time_is_up(self):
        with self.assertRaises(SystemExit) as stop:
            self.check(minutes=-1)
        self.assertEqual(stop.exception.code, 3)


if __name__ == "__main__":
    unittest.main()

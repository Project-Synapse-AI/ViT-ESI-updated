"""
Run one training job inside a Kaggle notebook, end to end:

  environment check -> regenerate frozen data -> fingerprint check -> train -> evaluate -> package

The notebook clones this repo at a pinned commit and calls this script; everything lands in
/kaggle/working/out (the notebook's saved output). Data and the repo live in /tmp, so the
~11 GB of simulations don't count against Kaggle's 20 GB output limit.

  python kaggle/run_on_kaggle.py --job smoke --model VIT
  python kaggle/run_on_kaggle.py --job full  --model VIT --train-args "-vit_depth 4"

smoke: 100 seed-0 training samples + 100 test2k_s1 samples, 2 epochs (checks the plumbing only).
timing: two uninterrupted matched DeepSIF epochs on the full frozen splits, plus both full evaluations.
full : the thesis protocol from #4 (8,000 loaded, 6,000 / 2,000 split, 100 epochs, batch 8, 5 dB,
       validation-loss checkpoint), scored on the held-out 2,000 and on test2k_s1.
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# Kaggle's "T4 x2" has two GPUs and Lightning's devices="auto" would train with DDP on both,
# doubling the effective batch (2 x 8). Pin every stage to one GPU, as in the local #4 runs.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# Child Python processes write into a pipe; stream progress immediately instead of
# waiting for Python's block buffer to fill.
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["VITESI_NOTEBOOK_TRACE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
SIMU = ROOT / "simulation/fsaverage/constrained/standard_1020/fsav_994/simu"
FINGERPRINTS = ROOT / "data_generation/fingerprints"
PROFILE_PATH = ROOT / "kaggle/training_profile.json"
DEEPSIF_PROFILE_PATH = ROOT / "kaggle/deepsif_training_profile.json"
DEEPSIF_SEGMENT_EPOCHS = 50
DEEPSIF_BATCHES_PER_EPOCH = 750

# Exactly the generator settings in data_generation/FROZEN_DATASETS.md.
DATASETS = {
    "train8k_s0": {"n": 8000, "smoke_n": 100, "args": ["--seed", "0"]},
    "test2k_s1": {"n": 2000, "smoke_n": 100, "args": ["--seed", "1"]},
    "widepeak2k_s2": {"n": 2000, "smoke_n": 100, "args": ["-c", "425", "-interdev", "0.5", "0.765", "0.02", "--seed", "2"]},
}
# requirements.txt minus torch/torchvision/torchaudio, which come with the Kaggle image (recorded in the manifest).
EXTRA_PACKAGES = ["pytorch-lightning>=2.2,<3", "mne>=1.6,<2", "colorednoise>=2.2,<3"]


class Job:
    def __init__(self, out):
        self.out = Path(out)
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        self.manifest = {"started_utc": _now(), "stages": []}

    def save(self):
        with open(self.out / "job_manifest.json", "w") as f:
            json.dump(self.manifest, f, indent=2)

    def run(self, stage, command, cwd=ROOT):
        record = {"stage": stage, "command": [str(c) for c in command], "started_utc": _now()}
        started = time.monotonic()
        print(f"\n=== {record['started_utc']} {stage}: {' '.join(shlex.quote(str(c)) for c in command)}", flush=True)
        self.manifest["stages"].append(record)
        self.save()
        log_path = self.out / "logs" / f"{stage}.log"
        with open(log_path, "w") as log:
            proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            stopped = threading.Event()
            monitor = threading.Thread(target=self.heartbeat, args=(stage, proc, stopped), daemon=True)
            monitor.start()
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                    log.flush()
                    marker, _, payload = line.partition(" ")
                    if marker in {"SIMULATION_PROGRESS", "FINGERPRINT_PROGRESS", "EVAL_PROGRESS",
                                  "TRAIN_PROGRESS", "DEEPSIF_BENCH"}:
                        event = {"utc": _now(), "stage": stage, "kind": marker, "progress": json.loads(payload)}
                        with (self.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(event) + "\n")
                proc.wait()
            finally:
                stopped.set()
                monitor.join(timeout=12)
        record.update(finished_utc=_now(), elapsed_s=round(time.monotonic() - started, 2), returncode=proc.returncode)
        self.save()
        print("STAGE_END " + json.dumps(record), flush=True)
        if proc.returncode != 0:
            raise SystemExit(f"HARD STOP: stage '{stage}' failed (exit {proc.returncode}); see {log_path}")

    def heartbeat(self, stage, proc, stopped):
        started = time.monotonic()
        while not stopped.wait(60):
            record = {"utc": _now(), "stage": stage, "pid": proc.pid,
                      "elapsed_s": round(time.monotonic() - started),
                      "child_running": proc.poll() is None}
            try:
                gpu = subprocess.run([
                    "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                record["gpu_index_util_percent_used_mib_total_mib"] = gpu.stdout.strip()
                record["gpu_query_returncode"] = gpu.returncode
            except (OSError, subprocess.TimeoutExpired) as error:
                record["gpu_query_error"] = str(error)
            # Heartbeats show process/resource state, not proof of advancing epochs.
            line = json.dumps(record)
            with (self.out / "heartbeat.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print("RESOURCE_HEARTBEAT " + line, flush=True)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def environment(job):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("HARD STOP: no CUDA GPU in this session (enable a GPU accelerator); no CPU fallback.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    job.manifest["environment"] = {
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_used": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout,
    }
    job.save()
    if dirty:
        raise SystemExit("HARD STOP: repo checkout is dirty; runs must come from a clean pinned commit.")


def install(job):
    job.run("install", [sys.executable, "-m", "pip", "install", "-q", *EXTRA_PACKAGES])
    # Every requirements.txt constraint must hold in the final environment.
    from importlib.metadata import version, PackageNotFoundError
    from packaging.requirements import Requirement

    bad = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        try:
            v = version(req.name)
        except PackageNotFoundError:
            bad.append(f"{req.name} missing")
            continue
        if req.specifier and v not in req.specifier:
            bad.append(f"{req.name} {v} not in {req.specifier}")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (job.out / "pip_freeze.txt").write_text(freeze)
    job.manifest["requirements_problems"] = bad
    job.save()
    if bad:
        raise SystemExit(f"HARD STOP: requirements not satisfied: {bad}")


def generate(job, name, n):
    spec = DATASETS[name]
    job.run(f"generate_{name}", [
        sys.executable, "data_generation/sereega/simu_extended_source.py", "-sin", name, "-ne", str(n),
        "-mk", "standard_1020", "-ss", "fsav_994", "-o", "constrained", "-sn", "fsaverage", "-rf", str(ROOT),
        "--leadfield_mat", str(ROOT / "anatomy/leadfield_75_20k.mat"), "-fs", "500", "-d", "1000",
        "-af", str(ROOT / "anatomy"), *spec["args"],
    ])
    command = [sys.executable, "data_generation/fingerprint_dataset.py", "check", str(SIMU / name),
               "-ref", str(FINGERPRINTS / f"{name}.json.gz")]
    if n != spec["n"]:
        command += ["-n", str(n)]
    job.run(f"fingerprint_{name}", command)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def notebook_out(source):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", source or ""):
        raise ValueError("Expected the attached Kaggle notebook as owner/slug")
    return Path("/kaggle/input/notebooks") / source / "out"


def require_resume_parity(job, source):
    path = notebook_out(source) / "job_manifest.json"
    donor = json.loads(path.read_bytes())
    parity = donor.get("resume_parity", {})
    if (
        donor["status"] != "passed" or donor["args"]["job"] != "resume-parity"
        or donor["training_profile_sha256"] != file_sha256(DEEPSIF_PROFILE_PATH)
        or not all(parity.get(key) is True for key in (
            "batch_fingerprints_exact", "worker_and_parent_rng_exact", "final_weights_and_optimizer_within_tolerance"
        ))
    ):
        raise ValueError("Attached notebook did not qualify checkpoint-resume parity")
    job.manifest["parity_source"] = {"notebook": source, "manifest_sha256": file_sha256(path),
                                     "commit": donor["environment"]["git_commit"]}
    job.save()


def write_segment_handoff(job, exported):
    run = exported.parents[1]
    manifest = json.loads((run / "run_manifest.json").read_bytes())
    if manifest["completed_epochs"] != DEEPSIF_SEGMENT_EPOCHS:
        raise ValueError("First segment did not complete the planned epoch boundary")
    verify_segment_steps(run, start=0, end=DEEPSIF_SEGMENT_EPOCHS * DEEPSIF_BATCHES_PER_EPOCH)
    best = Path(manifest["checkpoints"]["validation_loss"]["checkpoint"])
    last = best.with_name("last.ckpt")
    files = {path.relative_to(job.out.resolve()).as_posix(): file_sha256(path) for path in (last, best)}
    record = {"completed_epochs": DEEPSIF_SEGMENT_EPOCHS, "files": files,
              "last": last.relative_to(job.out.resolve()).as_posix(),
              "source_commit": job.manifest["environment"]["git_commit"],
              "training_profile_sha256": job.manifest["training_profile_sha256"],
              "parity_source": job.manifest["parity_source"]}
    (job.out / "segment_handoff.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    job.manifest.update(status="passed", finished_utc=_now(), segment_handoff=record)
    job.save()
    print("SEGMENT_HANDOFF " + json.dumps(record), flush=True)


def restore_segment_handoff(job, source):
    root = notebook_out(source)
    donor = json.loads((root / "job_manifest.json").read_bytes())
    path = root / "segment_handoff.json"
    record = json.loads(path.read_bytes())
    if (
        donor["status"] != "passed" or donor["args"]["job"] != "segment-start"
        or donor["segment_handoff"] != record or record["completed_epochs"] != DEEPSIF_SEGMENT_EPOCHS
        or record["source_commit"] != job.manifest["environment"]["git_commit"]
        or record["training_profile_sha256"] != file_sha256(DEEPSIF_PROFILE_PATH)
        or record["parity_source"] != job.manifest["parity_source"]
        or record["last"] not in record["files"] or len(record["files"]) != 2
    ):
        raise ValueError("Invalid checkpoint handoff for the second DeepSIF segment")
    for relative, digest in record["files"].items():
        relative = Path(relative)
        if relative.is_absolute() or relative.parts[0] != "training" or ".." in relative.parts or relative.suffix != ".ckpt":
            raise ValueError(f"Unexpected checkpoint path: {relative}")
        source_file = root / relative
        if file_sha256(source_file) != digest:
            raise ValueError(f"Checkpoint hash mismatch: {relative}")
        target = job.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target)
    job.manifest["checkpoint_handoff"] = {"notebook": source, "sha256": file_sha256(path), **record}
    job.save()
    return (job.out / record["last"]).resolve()


def verify_segment_steps(run, *, start, end):
    events = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    starts = [event for event in events if event["event"] == "train_start"]
    endings = [event for event in events if event["event"] == "train_end"]
    saves = [event for event in events if event["event"] == "checkpoint_save"]
    if (
        len(starts) != 1 or starts[0]["step"] != start or starts[0]["resumed"] != (start > 0)
        or len(endings) != 1 or endings[0]["step"] != end
        or not saves or saves[-1]["checkpoint_step"] != end
    ):
        raise ValueError("DeepSIF segment trace does not match the planned optimizer-step range")


def train(job, model, n_load, epochs, extra, *, pause=False, resume=None, audit_path=None):
    profile_path = DEEPSIF_PROFILE_PATH if model == "DEEPSIF" else PROFILE_PATH
    profile = json.loads(profile_path.read_text())
    if model == "DEEPSIF" and (
        profile["num_workers"] != 4 or not profile["persistent_workers"]
        or profile["batch_size"] != 8 or profile["devices"] != 1 or profile["precision"] != "32-true"
        or not profile.get("benchmark_sha256")
        or job.manifest["environment"]["gpu_used"] != [profile["gpu"]]
        or job.manifest["environment"]["torch"] != profile["torch"]
    ):
        raise SystemExit("HARD STOP: expected a parity-qualified matched DeepSIF profile")
    locked = {"-num_workers", "-pin_memory", "-persistent_workers", "-prefetch_factor",
              "-devices", "-precision", "-batch_size", "--bs", "-n_epochs", "--ep",
              "-to_load", "-per_valid", "-eeg_snr", "-loss", "-scaler",
              "-checkpoint_monitor", "-no_early_stop", "-resume", "-model", "-recovery_smoke_pause_epoch",
              "-epoch_rng", "-epoch_rng_audit", "-segment_after_epoch"}
    if any(str(arg).split("=", 1)[0] in locked for arg in extra):
        raise SystemExit("HARD STOP: extra arguments cannot override the frozen training profile/protocol")
    job.manifest["training_profile"] = profile
    job.manifest["training_profile_sha256"] = file_sha256(profile_path)
    job.save()
    # Save checkpoints/logs into Kaggle output during training, including failures.
    results = job.out.resolve() / "training"
    stage = f"train_{model}" + ("_pause" if pause else "_resume" if resume else "")
    job_type = job.manifest["args"]["job"]
    if audit_path:
        results = results / audit_path
        stage += f"_{audit_path}"
    job.run(stage, [
        sys.executable, "main_train.py", "train8k_s0", "-results_path", str(results),
        "-simu_type", "sereega", "-source_space", "fsav_994", "-electrode_montage", "standard_1020",
        "-orientation", "constrained", "-model", model, "-loss", "cosine", "-scaler", "linear",
        "-eeg_snr", "5", "-n_times", "500", "-per_valid", "0.25", "-to_load", str(n_load),
        "-n_epochs", str(epochs), "-batch_size", str(profile["batch_size"]), "-require_cuda",
        "-checkpoint_monitor", "validation_loss",
        *(["-save_comparison_checkpoint"] if model != "DEEPSIF" else []),
        "-plain_progress", "-save_last_checkpoint",
        "-num_workers", str(profile["num_workers"]),
        "-prefetch_factor", str(profile["prefetch_factor"]),
        "-devices", str(profile["devices"]), "-precision", profile["precision"],
        *(["-pin_memory"] if profile["pin_memory"] else []),
        *(["-persistent_workers"] if profile["persistent_workers"] else []),
        *(["-recovery_smoke_pause_epoch", "1"] if pause else []),
        *(["-resume", str(resume)] if resume else []),
        *(["-epoch_rng", "-epoch_rng_audit"] if audit_path in ("control", "split") else []),
        *(["-epoch_rng"] if job_type in ("segment-start", "segment-finish") else []),
        *(["-segment_after_epoch", str(DEEPSIF_SEGMENT_EPOCHS)] if job_type == "segment-start" else []),
        *(["-no_early_stop"] if any(arg.split("=", 1)[0] == "-sereega_noise_study" for arg in extra) else []),
        "-leadfield_mat", str(ROOT / "anatomy/leadfield_75_20k.mat"), "-simu_folder", str(SIMU / "train8k_s0"),
        *extra,
    ], cwd=ROOT / "model_training")
    if "Initializing distributed" in (job.out / "logs" / f"{stage}.log").read_text():
        raise SystemExit("HARD STOP: training ran distributed (more than one GPU); the protocol is single-GPU batch 8.")
    found =glob.glob(str(results / "**" / "trained_models" / f"{model}_model.pt"), recursive=True)
    if len(found) != 1:
        raise SystemExit(f"HARD STOP: expected one exported {model}_model.pt, found {found}")
    return Path(found[0])


def recovery_smoke(job, n_load, *, audit_path=None):
    exported = train(job, "DEEPSIF", n_load, 2, [], pause=True, audit_path=audit_path)
    run = exported.parents[1]
    last = run / "pl_checkpoints/validation_loss/last.ckpt"
    before = (run / "progress.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in before]
    saved = [event for event in events if event["event"] == "checkpoint_save"]
    if not last.is_file() or not saved or not any(event["event"] == "recovery_smoke_pause" for event in events):
        raise SystemExit("HARD STOP: recoverable epoch checkpoint was not produced")
    original = {"sha256": file_sha256(last), "step": saved[-1]["checkpoint_step"], "epoch": saved[-1]["checkpoint_epoch"]}
    if original["epoch"] != 0 or original["step"] <= 0:
        raise SystemExit("HARD STOP: recovery checkpoint did not stop after epoch one")
    shutil.copy2(run / "run_manifest.json", job.out / "recovery_initial_manifest.json")
    job.manifest["recovery"] = {"initial_checkpoint": original, "status": "checkpoint_saved"}
    job.save()
    print("RECOVERY_CHECKPOINT " + json.dumps(original), flush=True)
    exported = train(job, "DEEPSIF", n_load, 2, [], resume=last, audit_path=audit_path)
    resumed = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()[len(before):]]
    start = next((event for event in resumed if event["event"] == "train_start"), {})
    end = next((event for event in resumed if event["event"] == "train_end"), {})
    validations = [event for event in resumed if event["event"] == "validation_end"]
    recovery_manifest = json.loads((run / "run_manifest.json").read_text())
    if (
        not start.get("resumed") or start.get("step") != original["step"] or start.get("epoch") != 2
        or end.get("step") != 2 * original["step"] or len(validations) != 1
        or recovery_manifest["completed_epochs"] != 2 or not validations[0]["metrics"]
    ):
        raise SystemExit("HARD STOP: resumed training did not restore and finish at the expected epoch and step")
    job.manifest["recovery"].update(status="passed", resumed_from_step=start["step"], completed_step=end["step"],
                                    final_checkpoint_sha256=file_sha256(last),
                                    exported_weights_sha256=file_sha256(exported))
    job.save()
    return exported


def resume_parity(job, n_load):
    import torch

    legacy = train(job, "DEEPSIF", n_load, 2, [], audit_path="legacy")
    control = train(job, "DEEPSIF", n_load, 2, [], audit_path="control")
    split = recovery_smoke(job, n_load, audit_path="split")

    def read(path):
        checkpoint = path.parents[1] / "pl_checkpoints/validation_loss/last.ckpt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["global_step"] != 20:
            raise ValueError(f"Expected the epoch-two checkpoint: {checkpoint}")
        return state

    baseline, continuous, resumed = map(read, (legacy, control, split))
    for run in (continuous, resumed):
        torch.testing.assert_close(baseline["state_dict"], run["state_dict"], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(baseline["optimizer_states"], run["optimizer_states"], rtol=1e-5, atol=1e-7)
    for name in ("workers", "batch_fingerprints", "torch", "cuda", "numpy", "python"):
        torch.testing.assert_close(continuous["epoch_rng"][name], resumed["epoch_rng"][name], rtol=0, atol=0,
                                   msg=lambda message: f"{name}: {message}")
    job.manifest["resume_parity"] = {
        "batch_fingerprints_exact": True, "worker_and_parent_rng_exact": True,
        "final_weights_and_optimizer_within_tolerance": True, "rtol": 1e-5, "atol": 1e-7,
    }
    job.save()
    return split


def evaluate(job, model, ckpt, name, n, heldout, model_args):
    tag = f"{name}_heldout" if heldout else name
    command = [sys.executable, "model_training/ablation/evaluate.py", name, "-root_simu", str(ROOT),
               "-ckpt", str(ckpt), "-model", model, "-to_load", str(n), "-device", "cuda",
               "-eeg_snr", "5", "-seed", "0", "-out", str(job.out / "eval" / tag), *model_args]
    if heldout:
        command += ["-heldout", "-per_valid", "0.25"]
    job.run(f"eval_{tag}", command)
    with open(job.out / "eval" / tag / "summary.json") as f:
        metrics = json.load(f)["metrics"]
    return {"n": metrics["n"], **{k: v["mean"] for k, v in metrics.items() if isinstance(v, dict)}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", choices=["smoke", "full", "benchmark", "timing", "resume-parity",
                                      "segment-start", "segment-finish"], required=True)
    p.add_argument("--model", default="VIT", choices=["VIT", "1DCNN", "LSTM", "DEEPSIF"])
    p.add_argument("--train-args", default="", help="extra main_train.py flags, e.g. '-vit_depth 4'")
    p.add_argument("--eval-args", default="", help="matching evaluate.py flags, e.g. '-vit_depth 4'")
    p.add_argument("--widepeak", action="store_true", help="also regenerate widepeak2k_s2 and score it (A3)")
    p.add_argument("--a5-checks", action="store_true", help="Require matched-model CUDA unit checks before scientific stages")
    p.add_argument("--out", default="/kaggle/working/out")
    p.add_argument("--parity-notebook")
    p.add_argument("--handoff-notebook")
    args = p.parse_args()
    split = args.job in ("segment-start", "segment-finish")
    if (split or args.job in ("timing", "resume-parity")) and args.model != "DEEPSIF":
        p.error("timing and segmented jobs are defined for matched DeepSIF only")
    if bool(args.parity_notebook) != split or bool(args.handoff_notebook) != (args.job == "segment-finish"):
        p.error("split jobs require a parity notebook and segment-finish also requires the first segment")
    if args.model == "DEEPSIF" and args.job != "benchmark":
        if args.train_args or args.eval_args or args.widepeak or args.a5_checks:
            p.error("matched DeepSIF uses the frozen protocol and the two pinned synthetic evaluations")
        if not DEEPSIF_PROFILE_PATH.is_file():
            p.error("matched DeepSIF requires a parity-qualified benchmark profile before smoke or full training")

    smoke = args.job in ("smoke", "resume-parity")
    job = Job(args.out)
    job.manifest["args"] = vars(args)
    job.save()
    environment(job)
    resume = None
    if split:
        require_resume_parity(job, args.parity_notebook)
        if args.job == "segment-finish":
            resume = restore_segment_handoff(job, args.handoff_notebook)
    install(job)
    if args.a5_checks:
        if args.model not in ("1DCNN", "LSTM") or args.job == "benchmark":
            raise SystemExit("A5 checks require a CNN/LSTM scientific job")
        job.run("a5_model_checks", [sys.executable, "model_training/ablation/test_a5_matched.py"])

    if args.job == "benchmark":
        if args.model not in ("VIT", "DEEPSIF") or args.train_args or args.eval_args or args.widepeak:
            raise SystemExit("HARD STOP: benchmark uses fixed ViTESI or matched DeepSIF settings")
        script = "benchmark_deepsif.py" if args.model == "DEEPSIF" else "benchmark_training.py"
        generate(job, "train8k_s0", 8000)
        job.run("benchmark", [sys.executable, f"kaggle/{script}",
                "--simu-folder", str(SIMU / "train8k_s0"), "--out", str(job.out / "benchmark")])
        job.manifest.update(status="passed", finished_utc=_now(),
                            results=json.loads((job.out / "benchmark/benchmark.json").read_text()))
        job.save()
        return

    sizes = {name: (spec["smoke_n"] if smoke else spec["n"]) for name, spec in DATASETS.items()}
    names = ["train8k_s0", "test2k_s1"] + (["widepeak2k_s2"] if args.widepeak else [])
    if args.job == "segment-start":
        names = ["train8k_s0"]
    for name in names:
        generate(job, name, sizes[name])
    job.run("build_model_folder", [sys.executable, "model_training/ablation/build_model_folder.py", "-root", "."])

    if args.job == "resume-parity":
        ckpt = resume_parity(job, sizes["train8k_s0"])
    elif smoke and args.model == "DEEPSIF":
        ckpt = recovery_smoke(job, sizes["train8k_s0"])
    else:
        epochs = 2 if args.job in ("smoke", "timing") else 100
        ckpt = train(job, args.model, sizes["train8k_s0"], epochs, shlex.split(args.train_args), resume=resume)
    if args.job == "segment-start":
        write_segment_handoff(job, ckpt)
        return
    if args.job == "segment-finish":
        verify_segment_steps(ckpt.parents[1], start=DEEPSIF_SEGMENT_EPOCHS * DEEPSIF_BATCHES_PER_EPOCH,
                             end=100 * DEEPSIF_BATCHES_PER_EPOCH)
    model_args = shlex.split(args.eval_args)
    results = {
        "heldout": evaluate(job, args.model, ckpt, "train8k_s0", sizes["train8k_s0"], True, model_args),
        "test2k_s1": evaluate(job, args.model, ckpt, "test2k_s1", sizes["test2k_s1"], False, model_args),
    }
    if args.widepeak:
        results["widepeak2k_s2"] = evaluate(job, args.model, ckpt, "widepeak2k_s2", sizes["widepeak2k_s2"], False, model_args)

    run_dir = ckpt.parents[1]
    job.manifest.update(results=results, checkpoint=str(ckpt.relative_to(run_dir)),
                        checkpoint_sha256=file_sha256(ckpt), finished_utc=_now(), status="passed")
    job.save()
    print("\nRESULTS", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

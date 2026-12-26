"""Build a bounded NMM Batch job locally. Submitting it is a separate action."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# With --plan one Batch job runs many tasks. Each picks its own foci and output prefix, then frees the
# disk, because Batch reuses a VM for later tasks.
SELECT_TASK = """tasks=({tasks})
task=$((BATCH_TASK_INDEX + TASK_OFFSET))
regions=${{tasks[$task]:?No foci for task $task}}
run_id_task=$(printf 'task-%03d' "$task")
[ ! -e "$storage/$run_id/$run_id_task" ] || {{ echo "Output for $run_id_task already exists"; exit 1; }}
"""
PILOT_REGIONS = [0, 90, 180, 270, 360, 450, 541, 631, 721, 811, 901, 992]


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectivity", type=Path, required=True)
    parser.add_argument("--extractor-dir", type=Path, required=True)
    parser.add_argument("--uv-binary", type=Path, required=True, help="Linux x86-64 uv 0.13.4 executable")
    parser.add_argument("--bucket", required=True, help="Existing GCS bucket name, without gs://")
    parser.add_argument("--run-id", required=True, help="Unique job/output prefix")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regions", type=int, nargs="+", default=PILOT_REGIONS)
    parser.add_argument("--seed", type=int, default=809164922)
    parser.add_argument("--conditions", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--plan", type=Path, help="m3_foci.py file. Supplies foci, seed and conditions")
    parser.add_argument("--max-run-seconds", type=int, default=28800, help="Batch limit for the whole task")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,61}[a-z0-9]", args.bucket):
        parser.error("Supply a bare GCS bucket name")
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,61}[a-z0-9]", args.run_id):
        parser.error("Supply a lowercase Batch job ID using letters, digits and hyphens")

    plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
    if plan:
        args.regions = [r for task in plan["tasks"] for r in task]
        args.seed, args.conditions = plan["master_seed"], plan["conditions"]
        if len(args.regions) != plan["count"] or set(args.regions) & set(plan["excluded"]) or max(map(len, plan["tasks"])) > 4:
            parser.error("Invalid plan: wrong count, an excluded focus or more than four foci in a task")
    if (len(set(args.regions)) != len(args.regions) or not set(args.regions) <= set(range(994))
            or len(set(args.conditions)) != len(args.conditions) or args.seed < 1 or args.max_run_seconds < 7200):
        parser.error("Use unique regions in 0..993, unique conditions, a positive seed and at least 7200 seconds")

    inputs = {
        "model_training/real_data/generate_fresh_nmm.py": ROOT / "model_training/real_data/generate_fresh_nmm.py",
        "anatomy/leadfield_75_20k.mat": ROOT / "anatomy/leadfield_75_20k.mat",
        "anatomy/connectivity_998.zip": args.connectivity,
        "extractor/process_region.m": args.extractor_dir / "process_region.m",
        "requirements.txt": HERE / "requirements-tvb.lock",
        "uv": args.uv_binary,
    }
    for path in inputs.values():
        if not path.is_file():
            parser.error(f"Missing pilot input: {path}")
    with args.uv_binary.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            parser.error("The uv executable must be a Linux ELF binary")

    args.out.mkdir(parents=True, exist_ok=False)
    hashes = {name: sha256(path) for name, path in inputs.items()}
    archive = args.out / "inputs.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name, path in inputs.items():
            bundle.write(path, name)
        bundle.writestr("input-sha256.txt", "".join(f"{digest}  {name}\n" for name, digest in hashes.items()))

    archive_hash = sha256(archive)
    script = (HERE / "run_batch_pilot.sh").read_text(encoding="utf-8")
    script = script.replace("@RUN_ID@", args.run_id).replace("@ARCHIVE_SHA256@", archive_hash)
    # Setup and archiving. The pilot kept 4,600 s. The setup steps' own time limits add up to 3,180 s, the
    # slowest measured setup took 1,226 s and archiving about 1 s, so M3 keeps 3,600 s.
    reserve = 3600 if plan else 4600
    for key, value in {"GENERATION_SECONDS": args.max_run_seconds - reserve, "SEED": args.seed,
                       "REGIONS": "$regions" if plan else " ".join(map(str, args.regions)),
                       "SELECT_TASK": SELECT_TASK.format(tasks=" ".join(
                           "'" + " ".join(map(str, t)) + "'" for t in plan["tasks"])) if plan else "",
                       "CLEANUP": 'cd / && rm -rf "$work"\n    ' if plan else "",
                       "CONDITIONS": " ".join(map(str, args.conditions))}.items():
        script = script.replace(f"@{key}@", str(value))
    if plan:
        script = script.replace('output="$storage/$run_id/results"', 'output="$storage/$run_id/$run_id_task"')
    job = {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": script}}],
                "computeResource": {"cpuMilli": 3500, "memoryMib": 12000},
                "volumes": [{"gcs": {"remotePath": args.bucket}, "mountPath": "/mnt/disks/nmm-pilot"}],
                "maxRetryCount": 0,
                "maxRunDuration": f"{args.max_run_seconds}s",
            },
            "taskCount": 1,
            "parallelism": 1,
        }],
        "allocationPolicy": {
            "location": {"allowedLocations": ["regions/us-central1"]},
            "instances": [{"policy": {
                "machineType": "e2-standard-4", "provisioningModel": "STANDARD",
                "bootDisk": {"type": "pd-balanced", "sizeGb": "60"},
            }}],
        },
        "labels": {"study": "interictal-nmm", "scope": f"pilot-{len(args.regions)}", "owner": "synapseai"},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }
    (args.out / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    (args.out / "input-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    (args.out / "job.sh").write_text(script, encoding="utf-8", newline="\n")
    preview = {
        "run_id": args.run_id, "upload_archive_to": f"gs://{args.bucket}/{args.run_id}/inputs.zip",
        "results_prefix": f"gs://{args.bucket}/{args.run_id}/results/",
        "archive_sha256": archive_hash, "archive_bytes": archive.stat().st_size,
        "region": "us-central1", "machine": "e2-standard-4", "max_vms": 1,
        "max_run_hours": args.max_run_seconds / 3600, "retries": 0, "workers": 4,
        "pilot_regions": len(args.regions), "seed": args.seed, "conditions": args.conditions,
    }
    (args.out / "preview.json").write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")
    if plan:
        preview = json.loads((args.out / "preview.json").read_text())
        preview.update(tasks=len(plan["tasks"]), plan_sha256=sha256(args.plan), script_sha256=sha256(args.out / "job.sh"),
                       results_prefix=f"gs://{args.bucket}/{args.run_id}/task-NNN/")
        (args.out / "preview.json").write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()

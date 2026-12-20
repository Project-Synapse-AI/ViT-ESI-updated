"""Build a bounded NMM Batch job locally. Submitting it is a separate action."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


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
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,61}[a-z0-9]", args.bucket):
        parser.error("Supply a bare GCS bucket name")
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,61}[a-z0-9]", args.run_id):
        parser.error("Supply a lowercase Batch job ID using letters, digits and hyphens")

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
    job = {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": script}}],
                "computeResource": {"cpuMilli": 3500, "memoryMib": 12000},
                "volumes": [{"gcs": {"remotePath": args.bucket}, "mountPath": "/mnt/disks/nmm-pilot"}],
                "maxRetryCount": 0,
                "maxRunDuration": "28800s",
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
        "labels": {"study": "interictal-nmm", "scope": "pilot-12", "owner": "synapseai"},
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
        "max_run_hours": 8, "retries": 0, "workers": 4,
        "pilot_regions": 12, "seed": 809164922,
    }
    (args.out / "preview.json").write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()

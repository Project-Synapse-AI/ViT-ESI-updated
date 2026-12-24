"""Download M3 results and verify every task against the committed foci plan. Never reads model scores.

    python -m model_training.real_data.nmm_pilot.m3_fetch download --plan m3_foci.json --runs RUN_ID [RETRY_RUN_ID ...]
        --project PROJECT --bucket BUCKET --dest DIR
    python -m model_training.real_data.nmm_pilot.m3_fetch check --plan m3_foci.json --runs ... --dest DIR [--tasks 0-5]
        [--minutes 8]

With --minutes, `check` starts no new task after that time, keeps what passed in DEST/checked and exits 3. Run it again to
continue. A saved pass is used only while the task's files, its bucket listing, the plan and this code are unchanged.

Raw data stays in the bucket. Its file sizes are checked from the saved listing; its hashes were checked on the VM.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from hashlib import sha256 as hash_bytes
import io
import json
import pickle
from pathlib import Path
import re
import subprocess
import tarfile
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[3]
CHUNKS, SAMPLES, REGIONS = 10, 500, 994
SMALL = ("results.sha256", "exit-code.txt", "summary.json", "environment.json", "pilot.log", "stage.txt")
SAME_EVERYWHERE = ("connectivity_sha256", "leadfield_sha256", "extractor_sha256", "compatible_extractor_sha256",
                   "tvb_version", "python_version")


def digest(path):
    return hash_bytes(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def retry(action, attempts=5, wait=5):
    """Repeat only when the connection drops. A reply such as 403 or 404 still stops the download."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except HTTPError:
            raise
        except (OSError, HTTPException) as error:
            if attempt == attempts:
                raise
            print(f"Connection dropped ({type(error).__name__}), attempt {attempt} of {attempts}", flush=True)
            time.sleep(wait * attempt)


def download(args):
    token = subprocess.check_output(["gcloud.cmd", "auth", "print-access-token", "--project=" + args.project], text=True).strip()
    base = f"https://storage.googleapis.com/storage/v1/b/{args.bucket}/o"

    def get(url):
        with urlopen(Request(url, headers={"Authorization": "Bearer " + token}), timeout=300) as response:
            return response.read()

    def save(url, path, size):
        """Write to disk in pieces and resume a partial file, so a stopped download costs little."""
        partial = path.with_name(path.name + ".part")
        done = partial.stat().st_size if partial.exists() else 0
        if done >= size:
            partial.unlink(missing_ok=True)
            done = 0
        headers = {"Authorization": "Bearer " + token} | ({"Range": f"bytes={done}-"} if done else {})
        if size:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                require(response.status == (206 if done else 200), f"Unexpected reply {response.status} for {path.name}")
                with partial.open("ab" if done else "wb") as stream:
                    while piece := response.read(1 << 20):
                        stream.write(piece)
        else:
            partial.write_bytes(b"")
        require(partial.stat().st_size == size, f"Short download: {path.name}")
        partial.replace(path)

    for run in args.runs:
        listing, page = {}, ""
        while True:
            reply = json.loads(retry(lambda: get(f"{base}?fields=nextPageToken,items(name,size)&prefix={quote(run + '/', safe='')}"
                                   + (f"&pageToken={quote(page, safe='')}" if page else ""))))
            listing |= {o["name"][len(run) + 1:]: int(o["size"]) for o in reply.get("items", [])}
            page = reply.get("nextPageToken")
            if not page:
                break
        folder = args.dest / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "listing.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
        wanted = []
        for name, size in listing.items():
            leaf = name.split("/")[-1]
            if not name.startswith("task-") or not (leaf in SMALL or leaf in ("results.tar.gz", "complete.json")):
                continue
            path = folder / name
            if path.exists() and path.stat().st_size == size and leaf == "results.tar.gz":
                continue  # the check compares its hash
            path.parent.mkdir(parents=True, exist_ok=True)
            wanted.append((f"{base}/{quote(run + '/' + name, safe='')}?alt=media", path, size))
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(retry, lambda item=item: save(*item)) for item in wanted]
            for job in jobs:
                job.result()
        print(run, len(listing), "objects,", sum(listing.values()), "bytes in the bucket")


def check_task(job):
    """Return (task, run, rows, facts, error). Any inconsistency becomes an error, never a silent skip."""
    task, run, folder, plan, listing = job
    try:
        code = (folder / "exit-code.txt").read_text().strip()
        require(code == "0", f"exit code {code}")
        from model_training.real_data.nmm_benchmark import scan  # imports the model stack, only needed here
        archive = folder / "results.tar.gz"
        # Archive hash, region manifests, clip hashes, 500 Hz and leadfield are checked inside.
        rows, _ = scan((archive, digest(ROOT / "anatomy/leadfield_75_20k.mat")))
        summary = json.loads((folder / "summary.json").read_text())
        foci = plan["tasks"][task]
        require([r["region"] for r in summary["records"]] == foci, f"foci {[r['region'] for r in summary['records']]}, plan {foci}")
        facts, digests = set(), {}
        with tarfile.open(archive) as tar:
            files = {m.name.removeprefix("./"): m for m in tar if m.isfile()}
            read = lambda name: tar.extractfile(files[name]).read()
            require(json.loads(read("summary.json")) == summary, "summary differs from the archive")
            for record in summary["records"]:
                region = record["region"]
                seeds = []
                for c in plan["conditions"]:
                    initial, stochastic = map(int, np.random.SeedSequence([plan["master_seed"], region, c]).generate_state(2))
                    seeds.append(dict(condition=c, initial_state=initial, stochastic=stochastic))
                require(record["seed"] == plan["master_seed"] and record["condition_seeds"] == seeds, f"focus {region}: wrong seeds")
                require(record["chunks_per_condition"] == CHUNKS, f"focus {region}: wrong length")
                require({c["condition"] for c in record["clips"]} <= set(plan["conditions"]), f"focus {region}: unplanned condition")
                facts.add(tuple(record[k] for k in SAME_EVERYWHERE))
                inside = {n.split("/")[-1]: n for n in files if n.startswith(f"a{region}/source/nmm_fresh/a{region}/")}
                require(set(inside) == {Path(c["path"]).name for c in record["clips"]}, f"focus {region}: clip list differs")
                for clip in record["clips"]:
                    data = loadmat(io.BytesIO(read(f"a{region}/{clip['path']}")), variable_names=["data"])["data"]
                    require(data.shape == (SAMPLES, REGIONS) and np.isfinite(data).all(), f"focus {region}: invalid {clip['path']}")
                    digests[clip["sha256"]] = region
                trace = read(f"a{region}/unscaled_focus.npy")
                require(hash_bytes(trace).hexdigest() == record["unscaled_focus_sha256"]
                        and np.load(io.BytesIO(trace)).shape == (len(record["clips"]), SAMPLES), f"focus {region}: focal traces")
                for kind in [f"condition-{c}" for c in plan["conditions"]] + ["library"]:
                    prefix = f"checkpoints/a{region}/{kind}/"
                    done = folder / prefix / "complete.json"
                    require(done.is_file(), f"focus {region}: {kind} is incomplete")
                    manifest = json.loads(done.read_text())
                    require(manifest["region"] == region and manifest["seed"] == plan["master_seed"], f"focus {region}: {kind} identity")
                    for f in manifest["files"]:
                        require(listing.get(f"{folder.name}/{prefix}{f['file']}") == f["bytes"], f"focus {region}: stored size of {kind}/{f['file']}")
                    if kind == "library":
                        expected = {Path(c["path"]).name: c["sha256"] for c in record["clips"]} | {
                            "unscaled_focus.npy": record["unscaled_focus_sha256"],
                            "manifest.json": hash_bytes(read(f"a{region}/manifest.json")).hexdigest()}
                        require({f["file"]: f["sha256"] for f in manifest["files"]} == expected, f"focus {region}: library hashes")
                    else:
                        c = int(kind[-1])
                        require(manifest["condition_seeds"] == seeds[plan["conditions"].index(c)] and {f["file"] for f in manifest["files"]}
                                == {f"mean_iter_{c}_a_iter_{region}_{k}.mat" for k in range(CHUNKS)}, f"focus {region}: raw {kind}")
        yields = [dict(task=task, run=run, focus=f, accepted=sum(r["center"] == f for r in rows),
                       usable=sum(r["center"] == f and not r["excluded"] for r in rows)) for f in foci]
        return task, run, yields, (facts, digests, digest(archive)), ""
    except Exception as error:  # reported per task, and the command then fails
        return task, run, [], None, f"{type(error).__name__}: {error}"


def task_key(job):
    """Hash everything `check_task` reads."""
    task, run, folder, plan, listing = job
    files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix != ".part"]
    facts = [task, run, plan, {n: s for n, s in sorted(listing.items()) if n.startswith(folder.name + "/")},
             [(p.relative_to(folder).as_posix(), digest(p)) for p in files],
             [digest(p) for p in (Path(__file__), ROOT / "model_training/real_data/nmm_benchmark.py", ROOT / "anatomy/leadfield_75_20k.mat")]]
    return hash_bytes(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def check_task_saved(job, deadline):
    """`check_task`, keeping each pass. Failures are never kept. Returns None when the time is up."""
    folder = job[2]
    saved = folder.parents[1] / "checked" / f"{folder.parent.name}-{folder.name}.pkl"
    if time.time() > deadline:
        return None
    key = task_key(job)
    if saved.exists():
        old_key, result = pickle.loads(saved.read_bytes())
        if old_key == key:
            return result
    result = check_task(job)
    if not result[-1]:
        saved.parent.mkdir(exist_ok=True)
        partial = saved.with_suffix(".tmp")
        partial.write_bytes(pickle.dumps((key, result)))
        partial.replace(saved)
    return result


def check(plan, runs, dest, tasks, workers=4, minutes=None):
    """Return (accepted, problems). `accepted` maps each good task to its yields and archive hash."""
    foci = [f for t in plan["tasks"] for f in t]
    require(len(foci) == len(set(foci)) == plan["count"] and not set(foci) & set(plan["excluded"]), "Invalid plan")
    jobs, problems, accepted = [], [], {}
    for run in runs:
        folder = dest / run
        listing = json.loads((folder / "listing.json").read_text())
        for name in sorted({n.split("/")[0] for n in listing if n.startswith("task-")}):
            task = int(name[5:]) if re.fullmatch(r"task-\d{3}", name) else -1
            if not 0 <= task < len(plan["tasks"]):
                problems.append(f"{run}/{name}: not in the plan")
            elif task in tasks:
                jobs.append((task, run, folder / name, plan, listing))
    with ProcessPoolExecutor(workers) as pool:
        if minutes is None:
            results = list(pool.map(check_task, jobs))
        else:
            results = list(pool.map(check_task_saved, jobs, [time.time() + 60 * minutes] * len(jobs)))
    if None in results:
        print(f"Time is up: {sum(r is not None for r in results)} of {len(jobs)} tasks done. Run the same command again")
        raise SystemExit(3)
    failed, facts, owners = {}, {}, {}
    for task, run, yields, extra, error in results:
        if error:
            failed.setdefault(task, []).append(f"task {task} in {run}: {error}")
        elif task in accepted:
            problems.append(f"task {task}: more than one successful run ({accepted[task]['run']}, {run})")
        else:
            accepted[task] = dict(run=run, yields=yields, archive_sha256=extra[2])
            for fact in extra[0]:
                facts.setdefault(fact, []).append(task)
            for clip, focus in extra[1].items():
                if owners.setdefault(clip, focus) != focus:
                    problems.append(f"Same clip under foci {owners[clip]} and {focus}")
    for task in sorted(tasks):
        if task not in accepted:
            problems += failed.get(task, [f"task {task}: missing"])
        else:
            for message in failed.get(task, []):
                print("Failed attempt replaced by a good retry:", message)
    if len(facts) > 1:
        problems.append(f"Software or anatomy differs between tasks: {[v for v in facts.values()]}")
    return accepted, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("download", "check"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="Run IDs, retries last")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--project")
    parser.add_argument("--bucket")
    parser.add_argument("--tasks", help="Inclusive range such as 0-5. Default: every task in the plan")
    parser.add_argument("--minutes", type=float, help="Start no new task after this long, and keep finished ones")
    args = parser.parse_args()
    if args.step == "download":
        if not args.project or not args.bucket:
            parser.error("download needs --project and --bucket")
        return download(args)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    first, last = map(int, args.tasks.split("-")) if args.tasks else (0, len(plan["tasks"]) - 1)
    if not 0 <= first <= last < len(plan["tasks"]):
        parser.error("Task range is outside the plan")
    accepted, problems = check(plan, args.runs, args.dest, set(range(first, last + 1)), minutes=args.minutes)
    rows = [y for t in sorted(accepted) for y in accepted[t]["yields"]]
    empty = [y["focus"] for y in rows if not y["usable"]]
    if rows:
        with (args.dest / "yield.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} foci verified, {sum(y['accepted'] for y in rows)} clips, {sum(y['usable'] for y in rows)} usable. "
              f"No usable window: {len(empty)} foci ({len(empty) / len(rows):.0%}) {empty}")
        if len(empty) > 0.2 * len(rows):
            print("STOP CONDITION: more than 20% of finished foci have no usable window")
    (args.dest / "verified.json").write_text(json.dumps(dict(
        plan_sha256=digest(args.plan), complete=not problems and len(accepted) == len(plan["tasks"]), problems=problems,
        archives={t: dict(run=a["run"], sha256=a["archive_sha256"]) for t, a in sorted(accepted.items())}), indent=1), encoding="utf-8")
    print(f"Tasks {first}-{last}: {len(accepted)} verified, {len(problems)} problems")
    for problem in problems:
        print(" -", problem)
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()

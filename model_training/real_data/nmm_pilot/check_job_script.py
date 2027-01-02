"""Run the real start and exit code of an M3 job script in WSL, with fake Batch variables and no cloud.

    python model_training/real_data/nmm_pilot/check_job_script.py BUNDLE/job.sh m3_foci.json

Only the bucket path and the installation and simulation steps are replaced.
"""
import argparse
import json
from pathlib import Path
import subprocess

DRIVER = r"""
root=$(mktemp -d /tmp/m3-job-check.XXXXXXXX)
trap 'rm -rf "$root"' EXIT
cat > "$root/job.sh"
sed -i "s|^storage=.*|storage=$root/bucket|" "$root/job.sh"
run() {  # index offset mode
    env MODE="$3" BATCH_TASK_INDEX="$1" TASK_OFFSET="$2" TMP_ROOT="$root" bash "$root/job.sh" > "$root/log" 2>&1
}
for ((i = 0; i < COUNT; i++)); do
    run "$i" 0 ok; echo "task $i 0 $?"
done
find "$root/bucket" -name foci.txt | sort | while read -r f; do echo "foci $(basename "$(dirname "$f")") $(cat "$f")"; done
echo "codes $(cat "$root"/bucket/*/*/exit-code.txt | sort | uniq -c | xargs)"
echo "archives $(find "$root/bucket" -name results.sha256 | wc -l)"
before=$(find "$root/bucket" -type f -exec sha256sum {} + | sort | sha256sum)
run "$COUNT" 0 ok; echo "outside $? $(grep -c 'No foci for task' "$root/log")"
run 0 0 ok; echo "exists $? $(grep -c 'already exists' "$root/log")"
after=$(find "$root/bucket" -type f -exec sha256sum {} + | sort | sha256sum)
[ "$before" = "$after" ] && echo "untouched yes" || echo "untouched no"
rm -rf "$root/bucket"
run 0 6 ok; echo "offset $? $(ls "$root"/bucket/*)"
run 11 6 ok; echo "offset $? $(ls "$root"/bucket/* | tail -1)"
run 1 6 fail; echo "failure $? $(cat "$root"/bucket/*/task-007/exit-code.txt)"
echo "leftover $(cat "$root/workdirs" | while read -r d; do [ -e "$d" ] && echo "$d"; done | wc -l) of $(wc -l < "$root/workdirs")"
"""
BODY = """
echo "$work" >> "$TMP_ROOT/workdirs"
echo "$regions" > "$output/foci.txt"
mkdir -p "$work/regions/a0" && echo data > "$work/regions/a0/file"
[ "$MODE" = ok ] || false
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    text = args.script.read_text(encoding="utf-8")
    marker = "stage 'Installing Octave and system packages'"
    assert text.count(marker) == 1
    tasks = json.loads(args.plan.read_text(encoding="utf-8"))["tasks"]
    count = len(tasks)
    run = subprocess.run(["wsl.exe", "-e", "bash", "-c", f"COUNT={count}\n" + DRIVER],
                         input=(text.split(marker)[0] + BODY).encode(), capture_output=True, timeout=110)
    lines = run.stdout.decode().splitlines()
    assert run.returncode == 0, run.stderr.decode()
    got = {int(line.split()[1][5:]): list(map(int, line.split()[2:])) for line in lines if line.startswith("foci ")}
    rest = [line for line in lines if not line.startswith(("foci ", "task "))]
    print("\n".join(rest))
    assert [line for line in lines if line.startswith("task ")] == [f"task {i} 0 0" for i in range(count)]
    assert got == dict(enumerate(tasks)), "Assigned foci differ from the plan"
    assigned = [f for foci in got.values() for f in foci]
    assert len(assigned) == len(set(assigned)) == sum(map(len, tasks))
    assert rest == [f"codes {count} 0", f"archives {count}", "outside 1 1", "exists 1 1", "untouched yes",
                    "offset 0 task-006", "offset 0 task-017", "failure 1 1", f"leftover 0 of {count + 3}"], "Unexpected behaviour"
    print(f"All {len(assigned)} foci assigned exactly once across {count} tasks")


if __name__ == "__main__":
    main()

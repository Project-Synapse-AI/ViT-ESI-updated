"""Plans for extra rounds at the 242 training foci: same foci, new brain settings. Training foci only.

Every seed comes from (master seed, focus, condition), so each round needs its own master seed. This script fails if
any resulting seed was used in an earlier run or in another round. A plan that exists is compared, never rewritten.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from m3_foci import PILOT_REGIONS, sha256

HERE = Path(__file__).resolve().parent
ROUNDS = {"b": 809164925, "c": 809164926, "d": 809164927, "e": 809164928}
PILOT_SEED, PER_TASK = 809164922, 4


def seeds(master, foci, conditions):
    """{seed: where it is used}. The generator's own rule, see generate_fresh_nmm.py."""
    out = {}
    for f in foci:
        for c in conditions:
            for kind, s in zip(("initial", "stochastic"), np.random.SeedSequence([master, f, c]).generate_state(2)):
                if out.setdefault(int(s), (master, f, c, kind)) != (master, f, c, kind):
                    raise ValueError(f"Seed {s} is used twice")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Compare with the committed plans instead of writing them")
    args = parser.parse_args()
    first = json.loads((HERE / "train_foci.json").read_bytes())
    m3 = json.loads((HERE / "m3_foci.json").read_bytes())
    split = {f: s for task, names in zip(first["tasks"], first["splits"], strict=True) for f, s in zip(task, names, strict=True)}
    foci = [f for f, s in split.items() if s == "train"]
    m3_foci = [f for t in m3["tasks"] for f in t]
    if len(set(foci)) != 242 or set(foci) & (set(m3_foci) | set(PILOT_REGIONS)):
        raise SystemExit("Not the 242 training foci")
    used = {}
    runs = [(PILOT_SEED, PILOT_REGIONS, [0, 1, 2]), (m3["master_seed"], m3_foci, [0]), (first["master_seed"], list(split), [0])]
    for master, regions, conditions in runs + [(m, foci, [0]) for m in ROUNDS.values()]:
        new = seeds(master, regions, conditions)
        if used.keys() & new.keys():
            raise SystemExit(f"Master seed {master} repeats an earlier seed")
        used |= new
    tasks = [foci[i:i + PER_TASK] for i in range(0, len(foci), PER_TASK)]
    for name, master in ROUNDS.items():
        plan = dict(round=name, master_seed=master, conditions=[0], count=len(foci), excluded=PILOT_REGIONS,
                    counts={"train": len(foci)}, inputs_sha256={"train_foci.json": sha256(HERE / "train_foci.json")},
                    splits=[["train"] * len(t) for t in tasks], tasks=tasks)
        text, path = json.dumps(plan, indent=1) + "\n", HERE / f"train_round_{name}.json"
        if args.check or path.exists():
            assert path.read_text(encoding="utf-8") == text, path
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        print(name, master, len(foci), "foci", len(tasks), "tasks")
    print(len(used), "seeds, none repeated")


if __name__ == "__main__":
    main()

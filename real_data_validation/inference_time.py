"""Inference time of the models: one input (185 sensors x 500 samples) -> source activity (994 regions x 500 samples).

    python -m real_data_validation.inference_time [--n 60]

`forward` = network only; `predict` = network + amplitude scaling used in the validation; sLORETA = one matrix product
(the operator is built once). Median and 90th percentile in ms, on CPU and, if available, CUDA.
Writes `<RDV_OUT_DIR>/timing/timing.json`.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import torch

from . import paths
from .core import predict, sloreta_operator
from .models import load_leadfield, load_models


def bench(f, n: int = 60, warm: int = 15) -> tuple[float, float]:
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000), float(np.percentile(ts, 90) * 1000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60, help="timed repetitions")
    ap.add_argument("--models", nargs="+", default=["ViT-ESI seed 0", "DeepSIF", "1D-CNN", "LSTM"])
    a = ap.parse_args()
    models = load_models(a.models)
    G = load_leadfield()
    t0 = time.time()
    sl = sloreta_operator(G)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((185, 500))
    x /= np.abs(x).max()
    res = {"cpu": platform.processor(), "torch": torch.__version__, "cuda": torch.cuda.is_available(), "threads": torch.get_num_threads(),
           "sloreta_build_s": time.time() - t0, "params": {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}}
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for k, m in models.items():
            md = m.to(dev)
            xi = torch.from_numpy(x[None]).float().to(dev)

            def fwd():
                with torch.no_grad():
                    md(xi)
                if dev == "cuda":
                    torch.cuda.synchronize()

            res[f"{k}|{dev}|forward_ms"] = bench(fwd, a.n)
            if dev == "cpu":
                res[f"{k}|cpu|predict_ms"] = bench(lambda: predict(m, x, G, gfp_scale=True), a.n)
            m.to("cpu")
    res["sLORETA|cpu|apply_ms"] = bench(lambda: sl @ x, max(a.n, 100))
    out = paths.out_dir("timing") / "timing.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("written to", out)


if __name__ == "__main__":
    main()

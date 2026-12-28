"""Audit both saved region selections against the same union of labelled patches."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def regions(values):
    ids = set(values)
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < 994 for i in ids):
        raise ValueError("Expected zero-based region IDs on the 994-region atlas")
    return ids


def truth_reader(metadata):
    if metadata.is_dir():
        @lru_cache(maxsize=None)
        def sereega(key):
            index = int(key.removeprefix("id_"))
            path = metadata / f"{index}_md_json_flie.json"
            record = json.loads(path.read_text(encoding="utf8"))
            patches = record["act_src"]
            if int(record["id"]) != index or len(patches) != record["n_patch"]:
                raise ValueError(f"Inconsistent metadata for {key}")
            return regions(i for patch in patches.values() for i in patch), len(patches)

        return "sample", sereega

    labels = loadmat(metadata, variable_names=["selected_region"])["selected_region"]

    def nmm(key):
        rows = [int(index) for index in key.split("|")]
        if any(index < 0 or index >= len(labels) for index in rows):
            raise ValueError(f"Unknown metadata rows {key}")
        values = labels[rows, 0].ravel()
        active = values[values != 15213]
        if not np.equal(active, np.floor(active)).all():
            raise ValueError(f"Non-integer region IDs for {key}")
        return regions(active.astype(int)), len(rows)

    return "metadata_rows", nmm


def audit(path, metadata):
    key, read_truth = truth_reader(metadata)
    data = pd.read_csv(path, dtype={key: str})
    if data.empty or data.duplicated([key, "model", "snr_db"]).any():
        raise ValueError("Expected unique case/model/SNR rows")
    cases = data.groupby([key, "snr_db"])
    if not cases.size().eq(data.model.nunique()).all():
        raise ValueError("Incomplete model pairing")
    if "eeg_sha256" in data and not cases.eeg_sha256.nunique().eq(1).all():
        raise ValueError("EEG hashes differ or are missing within a case")

    records = []
    for row in data.to_dict("records"):
        truth, count = read_truth(row[key])
        if not truth or count != row["n_true_sources"]:
            raise ValueError(f"Truth mismatch for {row[key]}")
        for selector in ("deepsif_2022", "magnitude"):
            mask = regions(json.loads(row[f"{selector}_active_regions"]))
            hits = len(mask & truth)
            precision = hits / len(mask) if mask else np.nan
            recall = hits / len(truth)
            if bool(row[f"{selector}_empty"]) != (not mask):
                raise ValueError(f"Empty flag mismatch for {row[key]}")
            if selector == "deepsif_2022":
                np.testing.assert_allclose(
                    [precision, recall],
                    [row["deepsif_2022_precision"], row["deepsif_2022_recall"]],
                    atol=1e-10, rtol=0, equal_nan=True,
                )
            records.append(dict(
                snr_db=row["snr_db"], model=row["model"], selector=selector,
                sources="single" if count == 1 else "multiple",
                true_regions=len(truth), selected=len(mask), precision=precision,
                recall=recall, empty=int(not mask),
            ))

    return pd.DataFrame(records).groupby(["snr_db", "sources", "model", "selector"]).agg(
        cases=("selected", "size"), empty=("empty", "sum"), true_regions=("true_regions", "mean"),
        selected=("selected", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="per_case.csv containing both selectors' region IDs")
    parser.add_argument("metadata", type=Path, help="SEREEGA md folder or NMM test_sample_source.mat")
    args = parser.parse_args()
    print(audit(args.cases, args.metadata).to_csv(float_format="%.6f", lineterminator="\n"), end="")

"""Fit all ECHO profiles from directories of local, fixed-profile serving logs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from solver import fit, predict, err

DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.json"


def load(runs, profiles):
    encoder, decoder = defaultdict(list), defaultdict(list)
    seen = set()
    for run in runs:
        if not run.is_dir():
            raise ValueError(f"Expected a run directory: {run}")
        for file in sorted(run.rglob("DSTEP.jsonl")):
            folder = file.resolve().parent
            if folder in seen:
                raise ValueError(f"Duplicate calibration directory: {folder}")
            group = len(seen)
            seen.add(folder)
            with file.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    p = row["profile"]
                    if row["paired"] and p in profiles:
                        decoder[p].append(
                            (row["B"], row["S"], row["N"], row["period_ms"], group)
                        )
            with (folder / "E_EVENT_SCALARS.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    p = row["profile"]
                    if (
                        p in profiles
                        and row["source"] == "original_observe_E"
                        and row["visual_GPU_event_ms"]
                    ):
                        encoder[p].append(
                            (
                                row["E_connector_tokens"],
                                row["visual_GPU_event_ms"],
                                group,
                            )
                        )
    return encoder, decoder


def design(n):
    x = n / 1000
    return np.c_[np.ones_like(x), x, x * x]


def solve(rows, encode):
    *features, y, labels = np.asarray(rows, float).T
    if not all(np.isfinite(v).all() for v in [*features, y]) or min(y) <= 0:
        raise ValueError("Expected finite features and positive timings")

    def regress(mask):
        x = [v[mask] for v in features]
        if encode:
            return np.linalg.lstsq(design(*x), y[mask], rcond=None)[0]
        return fit(*x, y[mask])

    errors = []
    weights = []
    for group in np.unique(labels):
        test = labels == group
        if test.sum() < (30 if encode else 200) or (~test).sum() < (
            100 if encode else 500
        ):
            continue
        c = regress(~test)
        x = [v[test] for v in features]
        pred = design(*x) @ c if encode else predict(c, *x)
        errors.append(err(pred, y[test]))
        weights.append(test.sum())
    c = regress(slice(None))
    values = c if encode else np.concatenate(c)
    cv = (
        np.average(errors, axis=0, weights=weights).round(3).tolist()
        if weights
        else None
    )
    return values.tolist(), cv


def refit(runs):
    config = json.loads(DEFAULT.read_text())
    encoder, decoder = load(runs, config["models"])
    missing = []
    for p in config["models"]:
        e, d = len(encoder[p]), len(decoder[p])
        print(f"{p}: E={e} D={d}")
        if e < 60 or d < 300:
            missing.append(p)
    if missing:
        raise ValueError(
            "Need >=60 encoder and >=300 paired decode events per profile. Insufficient: "
            + ", ".join(missing)
        )
    for p, m in config["models"].items():
        m["E_ms"], e_cv = solve(encoder[p], True)
        m["GPU_max_coefficients"], d_cv = solve(decoder[p], False)
        print(f"{p} held-out [mean, p90] relative error (%): E={e_cv} D={d_cv}")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    try:
        result = json.dumps(refit(args.runs), indent=2, allow_nan=False)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    with args.out.open("x") as stream:
        stream.write(result + "\n")


if __name__ == "__main__":
    main()

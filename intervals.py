#!/usr/bin/env python3
"""95% intervals for test AP that reflect the limited test set, from saved predictions.

Images are resampled in groups (for example photo bursts), because images of one group are not independent.
Each resample is scored for every seed and averaged, so the interval belongs to the reported mean.
"""
import argparse
import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from detbench import metrics
from detbench.data import YoloDataset


class Capture(metrics.COCOeval):
    """Keeps the evaluator, so per-image matches can be reused instead of matching again for every resample."""
    last = None

    def accumulate(self, p=None):
        super().accumulate(p)
        Capture.last = self


metrics.COCOeval = Capture


def scorer(records, preds, n_classes, ignore_below):
    """Function from image positions (repeats allowed) to (AP50, AP)."""
    full = metrics.average_precision(records, preds, n_classes, ignore_below)
    e = Capture.last
    order = {k: i for i, k in enumerate(e._paramsEval.imgIds)}
    pos = np.array([order[r["id"]] for r in records])
    matches = np.array(e.evalImgs, dtype=object).reshape(n_classes, len(records))

    def score(pick):
        e.evalImgs = list(matches[:, pos[pick]].ravel())
        e.params.imgIds = e._paramsEval.imgIds = list(range(len(pick)))
        with contextlib.redirect_stdout(io.StringIO()):
            e.accumulate()
        p = e.eval["precision"][:, :, :, 0, 0]
        mean = lambda z: z[z > -1].mean() if (z > -1).any() else np.nan
        return mean(p[0]), mean(p)

    assert np.allclose(score(np.arange(len(records))), (full["AP50"], full["AP"]))
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="the --out folder of benchmark.py")
    p.add_argument("--clusters", type=Path, required=True, help="CSV with one row per image")
    p.add_argument("--image-column", default="file_name")
    p.add_argument("--cluster-column", required=True)
    p.add_argument("--resamples", type=int, default=1000)
    a = p.parse_args()
    with open(a.clusters, encoding="utf-8-sig", newline="") as f:
        cluster = {Path(r[a.image_column]).stem: r[a.cluster_column] for r in csv.DictReader(f)}
    runs = defaultdict(list)
    for f in sorted(a.out.glob("*/seed*/result.json")):
        runs[f.parent.parent.name].append((f.parent, json.loads(f.read_text(encoding="utf-8"))["config"]))
    if not runs:
        raise SystemExit("No finished runs")
    first = next(iter(runs.values()))[0][1]
    ds = YoloDataset(first["data"])
    records, n = ds.records("test"), len(ds.names)
    members = defaultdict(list)
    for i, r in enumerate(records):
        members[cluster[Path(r["path"]).stem]].append(i)
    members = [np.array(v) for v in members.values()]
    rng = np.random.default_rng(0)      # the same resamples for every model
    picks = [np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))]) for _ in range(a.resamples)]
    rows = []
    for model, items in runs.items():
        total, point = 0, 0
        for folder, cfg in items:
            if cfg["dataset_fingerprint"] != first["dataset_fingerprint"] or cfg["ignore_below"] != first["ignore_below"]:
                raise SystemExit("These runs used different datasets or settings")
            z = np.load(folder / "predictions.npz")
            s = scorer(records, {r["id"]: z[f"test_{r['id']}"] for r in records}, n, cfg["ignore_below"])
            point = point + np.array(s(np.arange(len(records)))) / len(items)
            total = total + np.array([s(k) for k in picks]) / len(items)
        lo, hi = np.nanpercentile(total, [2.5, 97.5], axis=0)
        rows.append(dict(model=model, runs=len(items), clusters=len(members), AP50=point[0], AP50_low=lo[0], AP50_high=hi[0],
                         AP=point[1], AP_low=lo[1], AP_high=hi[1]))
        print(f"{model:18} AP50 {point[0]:.3f} ({lo[0]:.3f} to {hi[0]:.3f})   AP {point[1]:.3f} ({lo[1]:.3f} to {hi[1]:.3f})", flush=True)
    with open(a.out / "intervals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()

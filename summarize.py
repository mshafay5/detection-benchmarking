#!/usr/bin/env python3
"""Mean and standard deviation over seeds, as CSV and a Markdown table."""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path, help="the --out folder of benchmark.py")
root = p.parse_args().out
runs, classes, settings = defaultdict(list), None, set()
for f in sorted(root.glob("*/seed*/result.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    m = dict(d["metrics"])
    classes = d["classes"]
    m.update({f"AP50 {c}": v for c, v in zip(classes, m.pop("AP50_per_class"))})
    runs[d["config"]["model"]].append({k: v for k, v in m.items() if isinstance(v, (int, float))})
    settings.add(json.dumps({k: d["config"][k] for k in ("dataset_fingerprint", "epochs", "batch", "ignore_below")}))
if not runs:
    raise SystemExit("No finished runs")
if len(settings) > 1:
    raise SystemExit("These runs used different datasets or settings and cannot be compared")
keys = list(next(iter(runs.values()))[0])
rows = []
for name, rs in sorted(runs.items(), key=lambda x: -st.mean(r["AP50"] for r in x[1])):
    row = dict(model=name, runs=len(rs))
    for k in keys:
        v = [r[k] for r in rs]
        row[k], row[k + " sd"] = round(st.mean(v), 4), round(st.stdev(v), 4) if len(v) > 1 else ""
    rows.append(row)
with open(root / "summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
show = ["AP50", "AP", "precision", "recall"] + [k for k in keys if k.startswith("AP50_") and k != "AP50_all_sizes"]
lines = ["| Model | Runs | " + " | ".join(show) + " |", "|---" * (len(show) + 2) + "|"]
for r in rows:
    lines.append(f"| {r['model']} | {r['runs']} | " + " | ".join(f"{r[k]:.3f}" + (f" ± {r[k + ' sd']:.3f}" if r[k + " sd"] != "" else "") for k in show) + " |")
(root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

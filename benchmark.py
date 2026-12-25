#!/usr/bin/env python3
"""Train and score object detectors on a YOLO-format dataset under one protocol.

Start one process per GPU with the same arguments; they share the work.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from detbench.models import DEFAULT, SPECS

ROOT = Path(__file__).resolve().parent


def parse_groups(items, n):
    out = {}
    for it in items or []:
        name, _, v = it.partition("=")
        g = [int(x) for x in v.split(",")]
        if len(g) != n or sorted(set(g)) != list(range(max(g) + 1)):
            raise SystemExit(f"--groups {it}: give one group number per class ({n}), counting from 0")
        out[name] = g
    return out


def fingerprint(ds):
    """Changes when any image name, split or label changes."""
    from detbench.data import label_path
    h = hashlib.sha256(json.dumps(ds.names).encode())
    for s, files in ds.splits.items():
        for f in files:
            h.update(f"{s}/{f.name}/{f.stat().st_size}".encode() + label_path(f).read_bytes())
    return h.hexdigest()[:16]


def train_one(cfg, out):
    import numpy as np
    import torch
    from detbench import metrics
    from detbench.data import YoloDataset
    a = SimpleNamespace(**cfg)
    torch.cuda.init()      # fixes the GPU choice before Ultralytics rewrites CUDA_VISIBLE_DEVICES
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    spec, ds = SPECS[a.model], YoloDataset(a.data)
    if spec.backend == "ultralytics":
        from detbench.ultra import run
    elif spec.backend == "hf":
        from detbench.hf import run
    else:
        from detbench.tv import run
    t0 = time.time()
    predict, n_params = run(spec, ds, out, a)
    minutes = (time.time() - t0) / 60
    val, test = ds.records("val"), ds.records("test")
    pv, pt = predict(val), predict(test)
    np.savez_compressed(out / "predictions.npz", **{f"{s}_{k}": metrics.top(v) for s, p in (("val", pv), ("test", pt)) for k, v in p.items()})
    res = metrics.score(val, pv, test, pt, len(ds.names), a.ignore_below, a.groups)
    import torchvision
    import transformers
    import ultralytics
    res.update(params_millions=round(n_params / 1e6, 1), train_minutes=round(minutes, 1), gpu=torch.cuda.get_device_name(0),
               versions=dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
                             transformers=transformers.__version__, ultralytics=ultralytics.__version__))
    tmp = out / "result.tmp"
    tmp.write_text(json.dumps(dict(config=cfg, classes=ds.names, metrics=res), indent=2), encoding="utf-8")
    tmp.replace(out / "result.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="YOLO dataset YAML with train, val and test")
    p.add_argument("--out", type=Path, default=ROOT / "runs/default", help="folder for this dataset's runs")
    p.add_argument("--models", nargs="+", default=DEFAULT, help="names from --list")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--ignore-below", type=float, default=0.0,
                   help="ignore unmatched predictions covering less than this fraction of the image, for datasets without small labels")
    p.add_argument("--groups", nargs="*", help="also score merged classes, e.g. pattern=0,0,1,1,2")
    p.add_argument("--force", action="store_true", help="retrain finished runs")
    p.add_argument("--list", action="store_true", help="list models and exit")
    p.add_argument("--dry-run", action="store_true", help="check the dataset and show the planned runs")
    p.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        return train_one(json.loads(Path(a.one[0]).read_text(encoding="utf-8")), Path(a.one[1]))
    if a.list:
        return print("\n".join(f"{s.name:18}{s.backend:13}{s.weights}{'   (default)' if s.name in DEFAULT else ''}" for s in SPECS.values()))
    if not a.data:
        p.error("--data is required")
    bad = [m for m in a.models if m not in SPECS]
    if bad:
        p.error(f"unknown models {bad}; see --list")
    from detbench.data import YoloDataset
    ds = YoloDataset(a.data)
    groups, fp = parse_groups(a.groups, len(ds.names)), fingerprint(ds)
    for s in ds.splits:
        r = ds.records(s)
        print(f"{s}: {len(r)} images, {sum(len(x['boxes']) for x in r)} boxes")
    out_root = a.out.resolve()
    (out_root / "weights").mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in a.seeds:
        for m in a.models:
            cfg = dict(model=m, data=str(a.data.resolve()), dataset_fingerprint=fp, seed=seed, epochs=a.epochs, batch=a.batch,
                       workers=a.workers, ignore_below=a.ignore_below, groups=groups, weights_dir=str(out_root / "weights"))
            out = out_root / m / f"seed{seed}"
            done = out / "result.json"
            if done.exists() and not a.force:
                old = json.loads(done.read_text(encoding="utf-8"))["config"]
                diff = [k for k in cfg if k not in ("workers", "weights_dir", "data") and old.get(k) != cfg[k]]
                if diff:
                    raise SystemExit(f"{out} was made with different settings ({', '.join(diff)}). Use another --out, or --force.")
                print(f"done     {m} seed {seed}")
                continue
            if a.dry_run:
                print(f"planned  {m} seed {seed}")
                continue
            out.mkdir(parents=True, exist_ok=True)
            lock = out / "lock"
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                print(f"skipped  {m} seed {seed}: another process has it (delete {lock} if that process is gone)")
                continue
            try:
                done.unlink(missing_ok=True)
                (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                print(f"start    {m} seed {seed} on GPU {a.gpu}", flush=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTHONIOENCODING="utf-8")
                with open(out / "train.log", "w", encoding="utf-8") as f:
                    code = subprocess.run([sys.executable, __file__, "--one", str(out / "config.json"), str(out)], env=env,
                                          stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            finally:
                lock.unlink(missing_ok=True)
            if code or not done.exists():
                failed.append(f"{m} seed {seed}")
                print(f"FAILED   {m} seed {seed}: see {out / 'train.log'}", flush=True)
            else:
                r = json.loads(done.read_text(encoding="utf-8"))["metrics"]
                print(f"finished {m} seed {seed}: AP50 {r['AP50']:.3f}, AP {r['AP']:.3f}, {r['train_minutes']} min", flush=True)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()

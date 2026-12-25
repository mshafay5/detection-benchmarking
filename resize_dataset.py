#!/usr/bin/env python3
"""Copy a YOLO dataset with smaller images, so that loading does not slow training down. Labels do not change."""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from detbench.data import YoloDataset, label_path, load_upright


def one(job):
    src, dst, side = job
    im = load_upright(src)
    im.thumbnail((side, side))
    im.save(dst, quality=95)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--side", type=int, default=1280, help="longest side in pixels")
    a = p.parse_args()
    ds, out = YoloDataset(a.data), a.out.resolve()
    files = [f for s in ds.splits.values() for f in s]
    if len({f.stem for f in files}) != len(files):
        raise SystemExit("Image names must be unique")
    for d in ("images", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(one, [(f, out / "images" / f"{f.stem}.jpg", a.side) for f in files], chunksize=8))
    d = dict(path=str(out), names=dict(enumerate(ds.names)))
    for s, fs in ds.splits.items():
        for f in fs:
            shutil.copyfile(label_path(f), out / "labels" / f"{f.stem}.txt")
        (out / f"{s}.txt").write_text("".join(f"images/{f.stem}.jpg\n" for f in fs), encoding="utf-8")
        d[s] = f"{s}.txt"
    (out / "data.yaml").write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    print(f"{len(files)} images written to {out}")

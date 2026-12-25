"""Training loop shared by the Hugging Face and torchvision detectors."""
import copy
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from .data import load_upright
from .metrics import average_precision


def resize(size):
    """(h, w) stretches the image to that shape; an int limits the longer side and keeps the shape."""
    return v2.Resize(None, max_size=size) if isinstance(size, int) else v2.Resize(size)


def augment(size):
    """Augmentation of the RT-DETR and D-FINE reference recipes, with colour changes last because they are slow on large images."""
    return v2.Compose([v2.RandomZoomOut(fill=0, side_range=(1, 2), p=.3), v2.RandomApply([v2.RandomIoUCrop()], p=.8),
                       v2.RandomHorizontalFlip(), resize(size), v2.RandomPhotometricDistort(p=.5), v2.SanitizeBoundingBoxes(min_size=1)])


class TrainSet(Dataset):
    def __init__(self, records, size):
        self.records, self.tf = records, augment(size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        im = tv_tensors.Image(np.asarray(load_upright(r["path"])).transpose(2, 0, 1).copy())
        b = torch.tensor([x[1:] for x in r["boxes"]], dtype=torch.float32).reshape(-1, 4)
        target = dict(boxes=tv_tensors.BoundingBoxes(b, format="XYXY", canvas_size=im.shape[-2:]),
                      labels=torch.tensor([x[0] for x in r["boxes"]], dtype=torch.int64))
        return self.tf(im, target)


class EvalSet(Dataset):
    def __init__(self, records, size):
        self.records, self.tf = records, resize(size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        im = torch.from_numpy(np.asarray(load_upright(self.records[i]["path"])).transpose(2, 0, 1).copy())
        return i, self.tf(im)


def collate(batch):
    return tuple(zip(*batch))


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def fit(net, params, optimizer, ds, out, a, size, n_classes, ignore_below):
    """Train, keep the averaged weights with the best validation AP, and return a predict function.

    `net` has loss(images, targets) and detect(images, sizes).
    """
    val = ds.records("val")
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(TrainSet(ds.records("train"), size), a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                        collate_fn=collate, persistent_workers=a.workers > 0, worker_init_fn=seed_worker, generator=gen, pin_memory=True)
    steps, warm = len(loader) * a.epochs, min(200, len(loader) * a.epochs // 10 + 1)
    base = [g["lr"] for g in optimizer.param_groups]
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    def predict(records, model=ema):
        res = {}
        for ids, ims in DataLoader(EvalSet(records, size), a.batch, collate_fn=collate, num_workers=min(2, a.workers)):
            part = [records[i] for i in ids]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                dets = model.detect([x.cuda() for x in ims], [(r["height"], r["width"]) for r in part])
            for r, d in zip(part, dets, strict=True):
                res[r["id"]] = d.float().cpu().numpy()
        return res

    best, step, log = -1.0, 0, []
    for epoch in range(a.epochs):
        net.train()
        t0, total = time.time(), 0.0
        for ims, targets in loader:
            f = min(1, (step + 1) / warm) * (.05 + .95 * .5 * (1 + math.cos(math.pi * step / steps)))
            for g, lr in zip(optimizer.param_groups, base):
                g["lr"] = lr * f
            with torch.autocast("cuda", torch.bfloat16):
                loss = net.loss([x.cuda(non_blocking=True) for x in ims], [{k: v.cuda() for k, v in t.items()} for t in targets])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, a.clip)
            optimizer.step()
            step += 1
            total += loss.item()
            d = .998 * (1 - math.exp(-step / 200))
            with torch.no_grad():
                for e, p in zip(ema.state_dict().values(), net.state_dict().values()):
                    e.lerp_(p, 1 - d) if e.is_floating_point() else e.copy_(p)
        ap = average_precision(val, predict(val), n_classes, ignore_below)
        log.append(dict(epoch=epoch + 1, loss=round(total / len(loader), 4), val_AP50=round(ap["AP50"], 4), val_AP=round(ap["AP"], 4),
                        seconds=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if ap["AP"] > best:
            best = ap["AP"]
            torch.save(ema.state_dict(), Path(out) / "best.pt")
    with open(Path(out) / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(log[0]))
        w.writeheader()
        w.writerows(log)
    ema.load_state_dict(torch.load(Path(out) / "best.pt", weights_only=True))
    return predict

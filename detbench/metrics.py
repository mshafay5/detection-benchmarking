"""One scoring method for every framework.

Predictions are {image id: array of (x1, y1, x2, y2, score, class)} in pixels of the upright image.
"""
import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

MAX_DET = 100


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def top(dets):
    dets = np.asarray(dets, float).reshape(-1, 6)
    return dets[np.argsort(-dets[:, 4], kind="stable")][:MAX_DET]


def regroup(records, preds, groups, nms=0.7):
    """Merge classes, then drop boxes that become duplicates of a higher-scoring box of the same group."""
    recs = [dict(r, boxes=[(groups[b[0]], *b[1:]) for b in r["boxes"]]) for r in records]
    out = {}
    for k, d in preds.items():
        d = top(d).copy()
        d[:, 5] = [groups[int(c)] for c in d[:, 5]]
        keep = []
        m = iou(d[:, :4], d[:, :4])
        for i in range(len(d)):
            if not any(d[i, 5] == d[j, 5] and m[i, j] > nms for j in keep):
                keep.append(i)
        out[k] = d[keep]
    return recs, out


def average_precision(records, preds, n_classes, ignore_below=0.0):
    """COCO AP. Unmatched predictions smaller than `ignore_below` of the image are ignored, not penalised.

    Areas are stored as fractions of the image, so the rule holds for any image size.
    """
    anns, dets, k = [], [], 0
    for r in records:
        full = r["width"] * r["height"]
        for c, x1, y1, x2, y2 in r["boxes"]:
            k += 1
            anns.append(dict(id=k, image_id=r["id"], category_id=int(c), iscrowd=0, bbox=[x1, y1, x2 - x1, y2 - y1],
                             area=(x2 - x1) * (y2 - y1) / full))
        for x1, y1, x2, y2, s, c in top(preds.get(r["id"], [])):
            dets.append(dict(image_id=r["id"], category_id=int(c), score=float(s),
                             bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)]))
    if not dets:
        return dict(AP50=0.0, AP=0.0, AP50_per_class=[0.0] * n_classes)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(images=[dict(id=r["id"], width=r["width"], height=r["height"]) for r in records],
                          annotations=anns, categories=[dict(id=i, name=str(i)) for i in range(n_classes)])
        gt.createIndex()
        dt = gt.loadRes(dets)
        full = {r["id"]: r["width"] * r["height"] for r in records}
        for a in dt.anns.values():
            a["area"] = a["bbox"][2] * a["bbox"][3] / full[a["image_id"]]
        e = COCOeval(gt, dt, "bbox")
        e.params.areaRng, e.params.areaRngLbl = [[ignore_below, 1e9]], ["all"]
        e.params.maxDets = [MAX_DET]
        e.evaluate()
        e.accumulate()
    p = e.eval["precision"][:, :, :, 0, 0]      # IoU x recall x class
    mean = lambda z: float(z[z > -1].mean()) if (z > -1).any() else float("nan")
    return dict(AP50=mean(p[0]), AP=mean(p), AP50_per_class=[mean(p[0, :, c]) for c in range(n_classes)])


def match(records, preds, ignore_below=0.0, thr=0.5):
    """Greedy matching at one IoU. Returns (score, is_tp) for every counted prediction, and the object count."""
    pairs, n = [], 0
    for r in records:
        g = np.array(r["boxes"], float).reshape(-1, 5)
        n += len(g)
        used = np.zeros(len(g), bool)
        d = top(preds.get(r["id"], []))
        m = iou(d[:, :4], g[:, 1:])
        for i in range(len(d)):
            ok = np.where((g[:, 0] == d[i, 5]) & ~used & (m[i] >= thr))[0]
            if len(ok):
                used[ok[np.argmax(m[i, ok])]] = True
                pairs.append((d[i, 4], 1))
            elif (d[i, 2] - d[i, 0]) * (d[i, 3] - d[i, 1]) >= ignore_below * r["width"] * r["height"]:
                pairs.append((d[i, 4], 0))
    return np.array(pairs, float).reshape(-1, 2), n


def best_threshold(pairs, n):
    """Score threshold with the highest F1. Use validation data only."""
    p = pairs[np.argsort(-pairs[:, 0], kind="stable")]
    tp = np.cumsum(p[:, 1])
    f1 = 2 * tp / (np.arange(1, len(p) + 1) + n)
    last = np.r_[p[1:, 0] != p[:-1, 0], True]      # tied scores can only be accepted together
    return float(p[np.argmax(np.where(last, f1, -1)), 0]) if len(p) else 1.0


def precision_recall(pairs, n, threshold):
    p = pairs[pairs[:, 0] >= threshold]
    tp = p[:, 1].sum()
    return float(tp / len(p)) if len(p) else 0.0, float(tp / n) if n else 0.0


def score(val, val_preds, test, test_preds, n_classes, ignore_below=0.0, groups=None):
    """All reported numbers. The operating threshold comes from validation; everything else is on test."""
    thr = best_threshold(*match(val, val_preds, ignore_below))
    precision, recall = precision_recall(*match(test, test_preds, ignore_below), thr)
    out = dict(average_precision(test, test_preds, n_classes, ignore_below),
               precision=precision, recall=recall, threshold=thr,
               val_AP=average_precision(val, val_preds, n_classes, ignore_below)["AP"])
    if ignore_below:
        out["AP50_all_sizes"] = average_precision(test, test_preds, n_classes)["AP50"]
    for name, g in (groups or {}).items():
        r, p = regroup(test, test_preds, g)
        a = average_precision(r, p, max(g) + 1, ignore_below)
        out[f"AP50_{name}"], out[f"AP_{name}"] = a["AP50"], a["AP"]
    return out

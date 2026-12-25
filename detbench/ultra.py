"""Ultralytics YOLO models."""
import json
import os
from pathlib import Path


def run(spec, ds, out, a):
    # A private settings folder keeps usage reporting and experiment loggers off for these runs only.
    cfg = Path(out) / "ultralytics_settings"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg)
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")
                     if k in settings})
    weights = Path(a.weights_dir) / spec.weights
    model = YOLO(str(weights))
    model.train(data=str(ds.write_resolved_yaml(out)), epochs=a.epochs, patience=a.epochs, imgsz=spec.imgsz,
                batch=a.batch, workers=a.workers, seed=a.seed, device=0, project=str(out), name="train", exist_ok=True,
                plots=False, verbose=False, deterministic=True)
    model = YOLO(str(Path(out) / "train/weights/best.pt"))

    def predict(records):
        # val() may give one box several classes, as the DETR models do; predict() keeps one and scores lower.
        split = next(k for k, f in ds.splits.items() if [str(x) for x in f] == [r["path"] for r in records])
        model.val(data=str(Path(out) / "data.yaml"), split=split, imgsz=spec.imgsz, batch=a.batch, workers=0, device=0, conf=.001,
                  max_det=100, save_json=True, plots=False, verbose=False, project=str(out), name=f"val_{split}", exist_ok=True)
        dets = json.loads((Path(out) / f"val_{split}/predictions.json").read_text(encoding="utf-8"))
        ids = {Path(r["path"]).name: r["id"] for r in records}
        first, last = min(d["category_id"] for d in dets), max(d["category_id"] for d in dets)
        assert first == 1 and last == len(ds.names), "Ultralytics no longer numbers classes from 1"
        res = {r["id"]: [] for r in records}
        for d in dets:
            x, y, w, h = d["bbox"]
            res[ids[d["file_name"]]].append((x, y, x + w, y + h, d["score"], d["category_id"] - 1))
        return res

    return predict, sum(p.numel() for p in model.model.parameters())

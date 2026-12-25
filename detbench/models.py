"""Models that can be benchmarked. Add a line here to add a model."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    name: str       # name on the command line and in the results
    backend: str    # ultralytics, hf or torchvision
    weights: str    # COCO-pretrained checkpoint
    imgsz: int = 640
    lr: float = 0.0           # 0: chosen by the framework
    lr_backbone: float = 0.0


def _yolo(family, stem, sizes):
    return [Spec(f"{family}{s}", "ultralytics", f"{stem}{s}.pt") for s in sizes]


def _detr(name, repo, imgsz=640):
    return Spec(name, "hf", repo, imgsz, 1e-4, 1e-5)


SPECS = {s.name: s for s in [
    *_yolo("YOLO11", "yolo11", "nsmlx"),
    *_yolo("YOLO12", "yolo12", "nsmlx"),
    *_yolo("YOLO26", "yolo26", "nsmlx"),
    _detr("RT-DETR-R18", "PekingU/rtdetr_r18vd"),
    _detr("RT-DETR-R34", "PekingU/rtdetr_r34vd"),
    _detr("RT-DETR-R50", "PekingU/rtdetr_r50vd"),
    _detr("RT-DETR-R101", "PekingU/rtdetr_r101vd"),
    _detr("RT-DETRv2-R18", "PekingU/rtdetr_v2_r18vd"),
    _detr("RT-DETRv2-R50", "PekingU/rtdetr_v2_r50vd"),
    _detr("RT-DETRv2-R101", "PekingU/rtdetr_v2_r101vd"),
    _detr("D-FINE-S", "ustc-community/dfine-small-coco"),
    _detr("D-FINE-M", "ustc-community/dfine-medium-coco"),
    _detr("D-FINE-L", "ustc-community/dfine-large-coco"),
    _detr("RF-DETR-S", "Roboflow/rf-detr-small", 512),
    _detr("RF-DETR-M", "Roboflow/rf-detr-medium", 576),
    Spec("Faster-R-CNN-R50", "torchvision", "fasterrcnn_resnet50_fpn_v2", 640, 0.01, 0.01),
]}

# One mid-sized model per family.
DEFAULT = ["Faster-R-CNN-R50", "YOLO11m", "YOLO12m", "YOLO26m",
           "RT-DETR-R50", "RT-DETRv2-R50", "D-FINE-M", "RF-DETR-M"]

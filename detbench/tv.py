"""Faster R-CNN from torchvision."""
import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .loop import fit


class Net(nn.Module):
    def __init__(self, spec, n):
        super().__init__()
        # The longer side is scaled to imgsz, which matches the letterboxed YOLO input.
        self.model = fasterrcnn_resnet50_fpn_v2(weights="COCO_V1", min_size=spec.imgsz, max_size=spec.imgsz, box_score_thresh=.001,
                                                box_detections_per_img=100, trainable_backbone_layers=5)
        self.model.roi_heads.box_predictor = FastRCNNPredictor(self.model.roi_heads.box_predictor.cls_score.in_features, n + 1)

    def loss(self, ims, targets):
        t = [dict(boxes=x["boxes"].as_subclass(torch.Tensor), labels=x["labels"] + 1) for x in targets]   # 0 is background
        return sum(self.model([i.as_subclass(torch.Tensor).float() / 255 for i in ims], t).values())

    def detect(self, ims, sizes):
        res = self.model([i.float() / 255 for i in ims])
        out = []
        for r, im, (h, w) in zip(res, ims, sizes):
            s = torch.tensor([w / im.shape[-1], h / im.shape[-2]] * 2, device=im.device)
            out.append(torch.cat([r["boxes"] * s, r["scores"][:, None], r["labels"][:, None].float() - 1], 1))
        return out


def run(spec, ds, out, a):
    net = Net(spec, len(ds.names)).cuda()
    params = [p for p in net.parameters() if p.requires_grad]
    a.clip = 10.0
    opt = torch.optim.SGD(params, spec.lr, momentum=.9, weight_decay=1e-4)
    return fit(net, params, opt, ds, out, a, spec.imgsz, len(ds.names), a.ignore_below), sum(p.numel() for p in net.parameters())

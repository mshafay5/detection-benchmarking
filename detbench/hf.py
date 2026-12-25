"""DETR-family detectors from Hugging Face transformers."""
import torch
from torch import nn

from .loop import fit


class Net(nn.Module):
    def __init__(self, spec, names):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        labels = dict(enumerate(names))
        self.model = AutoModelForObjectDetection.from_pretrained(
            spec.weights, id2label=labels, label2id={v: k for k, v in labels.items()}, ignore_mismatched_sizes=True, dtype=torch.float32)
        self.processor = AutoImageProcessor.from_pretrained(spec.weights)
        norm = self.processor.do_normalize
        self.register_buffer("mean", torch.tensor(self.processor.image_mean if norm else [0., 0, 0]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(self.processor.image_std if norm else [1., 1, 1]).view(3, 1, 1), persistent=False)

    def pixels(self, ims):
        return (torch.stack(list(ims)).float() / 255 - self.mean) / self.std

    def loss(self, ims, targets):
        h, w = ims[0].shape[-2:]
        scale = torch.tensor([w, h, w, h], device=ims[0].device)
        labels = []
        for t in targets:
            b = t["boxes"].as_subclass(torch.Tensor)
            labels.append(dict(class_labels=t["labels"], boxes=torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1) / scale))
        return self.model(pixel_values=self.pixels(ims), labels=labels).loss

    def detect(self, ims, sizes):
        o = self.model(pixel_values=self.pixels(ims))
        o.logits, o.pred_boxes = o.logits.float(), o.pred_boxes.float()
        res = self.processor.post_process_object_detection(o, threshold=.001, target_sizes=sizes)
        return [torch.cat([r["boxes"], r["scores"][:, None], r["labels"][:, None].float()], 1) for r in res]


def run(spec, ds, out, a):
    net = Net(spec, ds.names).cuda()
    params = [p for p in net.parameters() if p.requires_grad]
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    groups = [dict(params=[p for n, p in named if ("backbone" in n) == back and (p.ndim > 1) == decay],
                   lr=spec.lr_backbone if back else spec.lr, weight_decay=1e-4 if decay else 0.0)
              for back in (False, True) for decay in (False, True)]
    a.clip = .1
    return fit(net, params, torch.optim.AdamW([g for g in groups if g["params"]]), ds, out, a, (spec.imgsz, spec.imgsz),
               len(ds.names), a.ignore_below), sum(p.numel() for p in net.model.parameters())

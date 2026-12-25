"""Read YOLO-format datasets in any of the layouts Ultralytics accepts."""
from pathlib import Path

import yaml
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def label_path(image):
    """Ultralytics rule: the last 'images' folder in the path becomes 'labels'."""
    parts = list(Path(image).parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def upright_size(path):
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if im.getexif().get(274, 1) in (5, 6, 7, 8) else (w, h)


def load_upright(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def read_labels(path, n_classes):
    if not Path(path).exists():
        raise FileNotFoundError(f"No label file {path}. Use an empty file for an image without objects.")
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5:
            raise ValueError(f"{path}:{n}: expected 5 values, found {len(v)}")
        c, x, y, w, h = int(v[0]), *map(float, v[1:])
        if not 0 <= c < n_classes or not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"{path}:{n}: invalid class or box: {line.strip()}")
        rows.append((c, x, y, w, h))
    return rows


class YoloDataset:
    def __init__(self, yaml_path):
        self.yaml = Path(yaml_path).resolve()
        d = yaml.safe_load(self.yaml.read_text(encoding="utf-8"))
        root = Path(d.get("path") or ".")
        self.root = (root if root.is_absolute() else self.yaml.parent / root).resolve()
        names = d["names"]
        self.names = [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]
        self.splits = {s: self._images(d[s]) for s in ("train", "val", "test") if d.get(s)}
        for s in ("train", "val", "test"):
            if not self.splits.get(s):
                raise ValueError(f"The dataset needs a non-empty '{s}' split")
        seen = {}
        for s, files in self.splits.items():
            for f in files:
                if seen.setdefault(f, s) != s:
                    raise ValueError(f"{f} is in both '{seen[f]}' and '{s}'")

    def _images(self, value):
        out = []
        for v in value if isinstance(value, list) else [value]:
            p = Path(v) if Path(v).is_absolute() else self.root / v
            if p.is_dir():
                out += [f for f in p.rglob("*") if f.suffix.lower() in EXTS]
            elif p.suffix == ".txt" and p.exists():
                for line in p.read_text(encoding="utf-8").split("\n"):
                    if line.strip():
                        q = Path(line.strip())
                        out.append(q if q.is_absolute() else self.root / q)
            else:
                raise FileNotFoundError(f"Split not found: {p}")
        out = sorted(Path(f).resolve() for f in out)
        missing = [f for f in out if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} listed images are missing, first: {missing[0]}")
        return out

    def records(self, split):
        """One dict per image: path, upright size, and boxes as (class, x1, y1, x2, y2) in pixels."""
        out = []
        for i, f in enumerate(self.splits[split]):
            w, h = upright_size(f)
            boxes = []
            for c, x, y, bw, bh in read_labels(label_path(f), len(self.names)):
                boxes.append((c, max(0, (x - bw / 2) * w), max(0, (y - bh / 2) * h),
                              min(w, (x + bw / 2) * w), min(h, (y + bh / 2) * h)))
            out.append(dict(id=i, path=str(f), width=w, height=h, boxes=boxes))
        return out

    def write_resolved_yaml(self, folder):
        """Absolute-path copy for Ultralytics, whose handling of relative paths depends on global settings."""
        folder = Path(folder)
        d = dict(path=str(self.root), names=dict(enumerate(self.names)))
        for s, files in self.splits.items():
            (folder / f"{s}.txt").write_text("\n".join(f.as_posix() for f in files) + "\n", encoding="utf-8")
            d[s] = str(folder / f"{s}.txt")
        out = folder / "data.yaml"
        out.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
        return out

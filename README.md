# Detection Benchmarking

Train and compare object detectors from different frameworks on a YOLO-format dataset, with one protocol and one scoring method.

| Family | Models | Framework |
|---|---|---|
| Faster R-CNN | R50-FPN v2 | torchvision |
| YOLO11, YOLO12, YOLO26 | n, s, m, l, x | Ultralytics |
| RT-DETR | R18, R34, R50, R101 | Hugging Face transformers |
| RT-DETRv2 | R18, R50, R101 | Hugging Face transformers |
| D-FINE | S, M, L | Hugging Face transformers |
| RF-DETR | S, M | Hugging Face transformers |

By default one mid-sized model per family is trained (`python benchmark.py --list` shows the names).

## Setup

Python 3.10 or newer and an NVIDIA GPU. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA version first, then:

```bash
git clone https://github.com/mshafay5/detection-benchmarking.git
cd detection-benchmarking
pip install -r requirements.txt
python -m pytest -q
```

## Run

```bash
python benchmark.py --data /path/to/data.yaml --out runs/mydata --dry-run   # check the dataset
python benchmark.py --data /path/to/data.yaml --out runs/mydata --epochs 2 --seeds 0 --models YOLO26m   # quick test, use another --out
python benchmark.py --data /path/to/data.yaml --out runs/mydata             # full benchmark
python summarize.py runs/mydata                                             # mean ± standard deviation over seeds
```

With several GPUs, start one process per GPU with the same arguments and a different `--gpu`; they share the work.
Finished runs are skipped, so an interrupted benchmark can be restarted. A run that was interrupted starts again from its first epoch.
Changing the data or settings in an existing `--out` folder stops with an error, unless `--force` is given to retrain.

Large photos make loading slow. `python resize_dataset.py data.yaml datasets/small` makes a copy with a longest side of 1,280 pixels.

## Dataset

The YAML needs `train`, `val`, `test` and `names`. See `data.example.yaml`. Each split can be a folder, a list of folders, or a text file of
image paths. Labels are found by replacing the last `images` folder in the path with `labels`. Images without objects need an empty label file.
EXIF rotation is applied for every framework. An image listed in two splits is an error.

## Protocol

- All models start from COCO-pretrained weights and train for the same number of epochs (60 by default), with three seeds.
- The epoch with the best validation AP is kept. **All reported numbers are on the test split**, which is never used for a decision.
- AP is computed with pycocotools from the same prediction format for every model, with up to 100 detections per image.
- Precision and recall are at IoU 0.50, pooled over classes, at the score threshold with the best F1 on validation.
- Input is 640 pixels, except RF-DETR (576 for M, 512 for S), which keeps its native size. YOLO and Faster R-CNN keep the image shape;
  the DETR models stretch it to a square, as in their reference code.
- Optimiser and augmentation follow each family's usual recipe: Ultralytics defaults for YOLO; AdamW (1e-4, backbone 1e-5) for the DETR models;
  SGD (0.01) for Faster R-CNN. Nothing is tuned per dataset, so small differences between families should not be over-read.

### Options for partly labelled data

`--ignore-below 0.05` ignores unmatched predictions that cover less than 5% of the image, for datasets in which small objects were not labelled.
`--groups name=0,0,1` also scores merged classes, with one group number per class. Overlapping duplicates within a group are removed first.
This separates finding an object from naming its class.

### Confidence intervals

Seeds show how much training varies, not how much the scores depend on a small test set. `intervals.py` estimates the second from the saved
predictions, without retraining. It resamples images in groups, such as photo bursts or plants, given in a CSV with one row per image:

```bash
python intervals.py runs/mydata --clusters images.csv --image-column file_name --cluster-column capture_group
```

The result is written to `intervals.csv`. With few groups the intervals are approximate.

## Output

`runs/<name>/<model>/seed<k>/` holds `result.json` (settings, package versions, all metrics), `predictions.npz`, the training log and the best weights.
`summary.csv` and `summary.md` are written by `summarize.py`.

Usage reporting and experiment loggers of the frameworks are switched off. Only pretrained weights are downloaded.
Datasets, weights and runs are ignored by Git.

## Adding a model

Add one line to `detbench/models.py` for another Ultralytics or transformers checkpoint. A new framework needs a module with a `run` function;
`detbench/tv.py` is the shortest example.

## Changes from the first version

The separate YOLO and RT-DETR scripts were replaced. Results from them are not comparable with results from this version:
they reported validation scores, used two different AP implementations, and kept the best YOLO epoch but the last RT-DETR epoch.

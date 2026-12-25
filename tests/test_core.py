"""Run with: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detbench import metrics as m  # noqa: E402
from detbench.data import YoloDataset, label_path, load_upright  # noqa: E402

REC = [dict(id=0, width=100, height=100, boxes=[(0, 0, 0, 50, 50), (1, 50, 50, 100, 100)]),
       dict(id=1, width=200, height=100, boxes=[(0, 0, 0, 100, 100)])]
PERFECT = {0: [(0, 0, 50, 50, .9, 0), (50, 50, 100, 100, .8, 1)], 1: [(0, 0, 100, 100, .7, 0)]}


def test_perfect_predictions():
    a = m.average_precision(REC, PERFECT, 2)
    assert a["AP"] == pytest.approx(1) and a["AP50_per_class"] == pytest.approx([1, 1])
    assert m.precision_recall(*m.match(REC, PERFECT), .5) == (1, 1)


def test_no_predictions():
    assert m.average_precision(REC, {}, 2)["AP50"] == 0
    assert m.precision_recall(*m.match(REC, {}), .5) == (0, 0)


def test_wrong_class_only_counts_after_merging():
    swapped = {k: [(*d[:5], 1 - d[5]) for d in v] for k, v in PERFECT.items()}
    assert m.average_precision(REC, swapped, 2)["AP50"] == 0
    r, p = m.regroup(REC, swapped, [0, 0])
    assert m.average_precision(r, p, 1)["AP50"] == pytest.approx(1)


def test_merging_removes_duplicates():
    two = {0: [(0, 0, 50, 50, .9, 0), (0, 0, 50, 51, .8, 1)]}
    assert len(m.regroup(REC, two, [0, 0])[1][0]) == 1
    assert len(m.regroup(REC, two, [0, 1])[1][0]) == 2


def test_small_unmatched_predictions_can_be_ignored():
    extra = {0: [(90, 0, 100, 10, .99, 0), *PERFECT[0]], 1: PERFECT[1]}      # 1% of the image
    assert m.average_precision(REC, extra, 2)["AP50_per_class"][0] < .9
    assert m.average_precision(REC, extra, 2, .05)["AP50"] == pytest.approx(1)
    assert m.precision_recall(*m.match(REC, extra, .05), .5) == (1, 1)
    assert m.precision_recall(*m.match(REC, extra), .5)[0] == pytest.approx(.75)


def test_threshold_uses_f1_and_keeps_ties_together():
    pairs = np.array([[.9, 1], [.8, 1], [.5, 0], [.5, 1], [.1, 0]])
    assert m.best_threshold(pairs, 2) == .8
    assert m.best_threshold(np.array([[.5, 1], [.5, 0]]), 1) == .5


def make(tmp, rows="0 0.5 0.5 0.5 0.5\n", test="c"):
    for d in ("images", "labels"):
        (tmp / d).mkdir()
    ex = Image.Exif()
    ex[274] = 6
    for n in "abc":
        Image.new("RGB", (40, 20)).save(tmp / f"images/{n}.jpg", exif=ex)
        (tmp / f"labels/{n}.txt").write_text(rows)
    for s, n in (("train", "a"), ("val", "b"), ("test", test)):
        (tmp / f"{s}.txt").write_text(f"images/{n}.jpg\n")
    (tmp / "data.yaml").write_text("path: .\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: {0: leaf}\n")
    return tmp / "data.yaml"


def test_list_files_and_rotation(tmp_path):
    ds = YoloDataset(make(tmp_path))
    r = ds.records("train")[0]
    assert (r["width"], r["height"]) == (20, 40) == load_upright(r["path"]).size
    assert r["boxes"] == [(0, 5, 10, 15, 30)]
    assert YoloDataset(ds.write_resolved_yaml(tmp_path)).splits == ds.splits


def test_bad_datasets_are_rejected(tmp_path):
    (tmp_path / "x").mkdir(), (tmp_path / "y").mkdir()
    with pytest.raises(ValueError, match="both"):
        YoloDataset(make(tmp_path / "x", test="a"))
    with pytest.raises(ValueError, match="invalid"):
        YoloDataset(make(tmp_path / "y", rows="3 0.5 0.5 0.5 0.5\n")).records("train")


def test_label_path_changes_last_images_folder():
    assert label_path("/images/set/images/a.b.jpg") == Path("/images/set/labels/a.b.txt")


def test_resampled_score_matches_scoring_the_repeated_images():
    from intervals import scorer
    preds = {0: [(0, 0, 50, 50, .9, 0), (60, 0, 90, 30, .85, 0), (50, 50, 100, 100, .8, 1)], 1: [(0, 0, 60, 100, .7, 0)]}
    s = scorer(REC, preds, 2, 0.0)
    for pick in ([0, 0, 1], [1, 0, 1, 1]):
        rec = [dict(REC[k], id=i) for i, k in enumerate(pick)]
        want = m.average_precision(rec, {i: preds[k] for i, k in enumerate(pick)}, 2)
        assert s(np.array(pick)) == pytest.approx((want["AP50"], want["AP"]))

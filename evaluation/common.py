"""Datasets used by the evaluations. The classifier sees the exact same 48x48 crops on the PC and on the board."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pc"), str(ROOT / "deploy"), str(ROOT / "training" / "classifier"), str(ROOT / "evaluation")]
RESULTS = ROOT / "results"
from data import DATA, background, load, rows, split_tracks  # noqa: E402,F401


# GTSDB/Test labels number the classes alphabetically (0, 1, 10, 11, ..., 2, 20, ...); one box has the typo id 100,
# whose image shows a "Speed limit 100" sign (class 7).
TEST_CLASS = {i: c for i, c in enumerate(sorted(range(43), key=str))}
TEST_CLASS[100] = 7


def gtsdb(part):
    """part 'val' or 'test' -> (image paths, {name: [[x1,y1,x2,y2,class]...]})"""
    base = DATA / "work" / "gtsdb_sign" / part / "images"
    official = {}
    for line in (ROOT / "training" / "detector" / "gtsdb_train_gt.txt").read_text().splitlines():
        n, *v = line.split(";")
        official.setdefault(Path(n).stem, []).append([int(x) for x in v])
    paths, gt = sorted(base.glob("*.jpg")), {}
    for p in paths:
        if part != "test":
            gt[p.name] = official.get(p.stem, [])
            continue
        f, gt[p.name] = DATA / "DataSets/GTSDB/Test/labels" / f"{p.stem}.txt", []
        for line in f.read_text().splitlines() if f.exists() else []:
            c, x, y, w, h = map(float, line.split())
            gt[p.name].append([(x - w / 2) * 1360, (y - h / 2) * 800, (x + w / 2) * 1360, (y + h / 2) * 800, TEST_CLASS[int(c)]])
    return paths, gt


def classifier_sets():
    val = load(split_tracks(rows("Train"))[1], False)
    test = load(rows("Test"), False)
    return dict(val=val, test=test, bg_val=background("val", 12, False), bg_test=background("test", 12, False, seed=1))


def read(p):
    return cv2.imread(str(p))


def stat(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)))

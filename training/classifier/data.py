"""GTSRB + outlier crops, kept as uint8 arrays and augmented on the GPU."""
import csv
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tsr.preprocess import cls_crop  # noqa: E402

DATA = Path(os.environ.get("TSR_DATA", ROOT))  # folder holding DataSets/ and work/
GTSRB = DATA / "DataSets" / "GTSRB"
CTX, BIG = 0.25, 72  # training crops keep 25 % context around the sign, so augmentation can shift the box


def rows(name):
    with open(GTSRB / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def roi(r):
    return [int(r["Roi.X1"]), int(r["Roi.Y1"]), int(r["Roi.X2"]) + 1, int(r["Roi.Y2"]) + 1]


def split_tracks(rs, frac=0.15, seed=42):
    """Validation holds whole tracks (30 frames of one physical sign) so it does not leak."""
    tracks = defaultdict(list)
    for r in rs:
        tracks[tuple(Path(r["Path"]).stem.split("_")[:2])].append(r)
    by = defaultdict(list)
    for k in sorted(tracks):
        by[k[0]].append(k)
    rng, tr, va = random.Random(seed), [], []
    for ks in by.values():
        rng.shuffle(ks)
        n = max(1, round(len(ks) * frac))
        for i, k in enumerate(ks):
            (va if i < n else tr).extend(tracks[k])
    return tr, va


def ctx_crop(img, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    p = int(max(w, h) * CTX) + 2
    im = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
    dx, dy = round(w * CTX), round(h * CTX)
    c = im[y1 + p - dy:y2 + p + dy, x1 + p - dx:x2 + p + dx]
    return cv2.cvtColor(cv2.resize(c, (BIG, BIG), interpolation=cv2.INTER_AREA if min(c.shape[:2]) > BIG
                                   else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def load(rs, train):
    def one(r):
        im = cv2.imread(str(GTSRB / r["Path"]))
        return ctx_crop(im, roi(r)) if train else cls_crop(im, roi(r))
    with ThreadPoolExecutor(12) as ex:
        x = np.stack(list(ex.map(one, rs)))
    return x, np.array([int(r["ClassId"]) for r in rs])


def background(part, per_image, train, seed=0):
    """Sign-free square crops from the GTSDB part 'train' / 'val' / 'test' (part of the detector split)."""
    base, rng, out = DATA / "work" / "gtsdb_sign" / part, random.Random(seed), []
    for p in sorted((base / "images").glob("*.jpg")):
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        gt = [[float(v) for v in l.split()[1:]] for l in (base / "labels" / f"{p.stem}.txt").read_text().splitlines()]
        gt = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H) for x, y, w, h in gt]
        n = 0
        while n < per_image:
            s = int(16 * (128 / 16) ** rng.random())
            x, y = rng.randint(0, W - s), rng.randint(0, H - s)
            if any(x < b[2] and x + s > b[0] and y < b[3] and y + s > b[1] for b in gt):
                continue
            box = [x, y, x + s, y + s]
            out.append(ctx_crop(im, box) if train else cls_crop(im, box))
            n += 1
    return np.stack(out)

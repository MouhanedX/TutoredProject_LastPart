"""PC step: calibration tensors for the INT8 quantizer (training images only, same preprocessing as the demo).
    TSR_DATA=<folder with DataSets/ and work/> python deploy/make_calibration.py calib.npz [closeups folder]
With the close-ups (training/detector/make_closeups.py), half of the detector pictures are close-ups and half of the signs
have the defects of robust.py (tilt, light, stripes, glare, blur), like the training data of the final models."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training" / "classifier")]
from tsr.preprocess import letterbox  # noqa: E402
from data import DATA, load, rows, split_tracks  # noqa: E402

out, close = Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None
rng = random.Random(0)
imgs = sorted((DATA / "work/gtsdb_sign/train/images").glob("*.jpg"))
pick = rng.sample(imgs, 100 if close else 200)
if close:
    pick += rng.sample(sorted((close / "train/images").glob("*.jpg")), 100)
    rng.shuffle(pick)
det = np.stack([letterbox(cv2.imread(str(p)))[0] for p in pick])
rs = rng.sample(split_tracks(rows("Train"))[0], 1000)
cls, _ = load(rs, False)
if close:
    import torch
    from robust import defects
    torch.manual_seed(0)
    x = torch.from_numpy(load(rs[500:], True)[0]).permute(0, 3, 1, 2).float() / 127.5 - 1
    cls[500:] = ((defects(x) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
np.savez(out, det=det, cls=cls)
print("calibration", det.shape, cls.shape)

"""Draws the example pictures of the README from the two public datasets. Writes docs/figures/{detections,closeups,sign_defects}.jpg.
Needs the datasets and a GPU:    TSR_DATA=<folder with DataSets/ and work/> python docs/make_examples.py"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "training" / "detector")]
import eval_pc  # noqa: E402  (also sets the import paths)
from data import load, rows, split_tracks  # noqa: E402
from make_closeups import H, SETS, W, paste  # noqa: E402
from robust import light, stripes, warp  # noqa: E402
from tsr.classes import CLASS_NAMES  # noqa: E402

GREEN, WHITE = (88, 209, 48), (255, 255, 255)


def grid(pictures, columns, gap=10):
    h, w = pictures[0].shape[:2]
    lines = []
    for i in range(0, len(pictures), columns):
        line = []
        for p in pictures[i:i + columns]:
            line += [p, np.full((h, gap, 3), 255, np.uint8)]
        lines += [np.hstack(line[:-1]), np.full((gap, columns * (w + gap) - gap, 3), 255, np.uint8)]
    return np.vstack(lines[:-1])


def detections():
    """Final models (FP32, on the PC) on scenes of the GTSDB test set, enlarged around the signs."""
    det, cls = eval_pc.load_models("cuda")
    out = []
    for name, x0, y0, w in (("00668", 560, 20, 800), ("00802", 360, 60, 800), ("00839", 760, 120, 600), ("00723", 640, 200, 600)):
        p = SETS / "test" / "images" / f"{name}.jpg"
        im, k = cv2.imread(str(p)), 960 / w
        view = cv2.resize(im[y0:y0 + w * 9 // 16, x0:x0 + w], (960, 540), interpolation=cv2.INTER_CUBIC)
        for x1, y1, x2, y2, score, c, _, known in eval_pc.run_system(det, cls, [p], .5)[0][p.name]:
            if score < .25 or not known:
                continue
            a, b = (int((x1 - x0) * k), int((y1 - y0) * k)), (int((x2 - x0) * k), int((y2 - y0) * k))
            if a[0] < 0 or b[0] > 960:
                continue
            cv2.rectangle(view, a, b, GREEN, 3)
            text = CLASS_NAMES[c]
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, .75, 1)[0][0]
            x = a[0] - tw - 24 if b[0] + tw + 24 > 960 else b[0] + 8
            y = (a[1] + b[1]) // 2
            cv2.rectangle(view, (x, y - 18), (x + tw + 14, y + 16), GREEN, -1)
            cv2.putText(view, text, (x + 7, y + 8), cv2.FONT_HERSHEY_DUPLEX, .75, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(view)
    cv2.imwrite(str(OUT / "detections.jpg"), grid(out, 2), [cv2.IMWRITE_JPEG_QUALITY, 88])


def closeups():
    """Pictures made like the ones of the detector's second training: large, tilted signs pasted on training scenes.
    Only the ones where the sign is pasted alone are drawn."""
    R, out = random.Random(11), []
    np.random.seed(5)
    big = [r for r in split_tracks(rows("Train"))[0] if min(int(r["Width"]), int(r["Height"])) >= 90]
    scenes = sorted((SETS / "train" / "images").glob("*.jpg"))
    while len(out) < 6:
        im = cv2.resize(cv2.imread(str(R.choice(scenes))), (W, H), interpolation=cv2.INTER_AREA)
        got = paste(im, R.choice(big), R, R.randint(190, 480))
        if got:
            x1, y1, x2, y2 = map(int, got[0])
            if max(abs(p - q) for p, q in zip(*got)) > 12:  # pasted with a background around the sign
                continue
            cv2.rectangle(im, (x1, y1), (x2, y2), WHITE, 9)
            cv2.rectangle(im, (x1, y1), (x2, y2), GREEN, 5)
            out.append(cv2.resize(im, (640, 376), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(OUT / "closeups.jpg"), grid(out, 3), [cv2.IMWRITE_JPEG_QUALITY, 88])


def sign_defects():
    """The same training signs with each defect used to train the classifier (48x48 pixels, enlarged)."""
    R = random.Random(4)
    big = [r for r in split_tracks(rows("Train"))[0] if int(r["Width"]) >= 90]
    by = {c: [r for r in big if int(r["ClassId"]) == c] for c in (2, 14, 13, 25, 38, 12, 17, 28)}
    x = torch.from_numpy(load([R.choice(v) for v in by.values() if v], True)[0]).permute(0, 3, 1, 2).float() / 127.5 - 1
    torch.manual_seed(3)
    f, p = (lambda v: v.clamp(0, 1) * 2 - 1), (lambda v: (v + 1) / 2)
    plain = warp(x, 0, 0, (1, 1), 0)
    views = [("original", plain), ("tilt up to 35", warp(x, 35, .15)), ("burnt-out light", f(light(p(plain), (1.5, 2.2)))),
             ("stripes and glare", f(stripes(p(plain), .2, .8))), ("blur", warp(x, 5, 0, move=.08)),
             ("all together", f(stripes(light(p(warp(x, 30, .1, move=.04)), (1.2, 2.)))))]
    lines = []
    for name, v in views:
        signs = [cv2.resize(cv2.cvtColor(((s.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (150, 150),
                            interpolation=cv2.INTER_CUBIC) for s in v]
        label = np.full((150, 270, 3), 255, np.uint8)
        cv2.putText(label, name, (6, 84), cv2.FONT_HERSHEY_DUPLEX, .85, (40, 40, 40), 1, cv2.LINE_AA)
        lines.append(np.hstack([label, grid(signs, len(signs), 8)]))
        lines.append(np.full((8, lines[0].shape[1], 3), 255, np.uint8))
    cv2.imwrite(str(OUT / "sign_defects.jpg"), np.vstack(lines[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    for step in (closeups, sign_defects, detections):
        step()
        print("written", step.__name__)

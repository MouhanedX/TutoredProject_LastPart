"""Extra detector pictures: signs close to the camera, tilted, alone or on a plain background (GTSDB has only small, upright
signs). GTSRB signs are pasted on GTSDB pictures of the same part, so no test sign or test scene is used for training.

    TSR_DATA=<folder with DataSets/ and work/> python training/detector/make_closeups.py out_folder
writes out_folder/{train,val,test}/{images,labels} and data.yaml (GTSDB train twice + close-ups; val: both)."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "classifier")]
from data import DATA, GTSRB, roi, rows, split_tracks  # noqa: E402

W, H = 1280, 752
TRI = {11, *range(18, 32)}
SETS = DATA / "work" / "gtsdb_sign"


def shape(c, w, h):
    """Outline of the sign in its box, slightly enlarged."""
    if c in TRI:
        p = [(.5, -.04), (1.05, 1.02), (-.05, 1.02)]
    elif c == 13:
        p = [(.5, 1.04), (1.05, -.02), (-.05, -.02)]
    elif c == 12:
        p = [(.5, -.03), (1.03, .5), (.5, 1.03), (-.03, .5)]
    else:
        p = [(.5 + .52 * np.cos(a), .5 + .52 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
    return np.float32([(x * w, y * h) for x, y in p])


def paste(img, r, R, size):
    """One sign of `size` pixels on img; returns the upright box around the sign's outline."""
    im = cv2.imread(str(GTSRB / r["Path"]))
    x1, y1, x2, y2 = roi(r)
    k = size / max(x2 - x1, y2 - y1)
    m = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    P = shape(int(r["ClassId"]), (x2 - x1) * k, (y2 - y1) * k) + np.float32([x1 * k, y1 * k])
    if R.random() < .5:  # the sign alone
        a = np.zeros(m.shape[:2], np.float32)
        cv2.fillPoly(a, [np.int32(P)], 1.)
    else:  # the sign on a plain background with a border
        page = R.choice([(255, 255, 255), (250, 250, 250), (20, 20, 20), (0, 200, 255), (60, 170, 250),
                         tuple(R.randint(0, 255) for _ in range(3))])
        clean = R.random() < .5  # only the sign on the plain background, without its own surroundings
        if clean:
            a = np.zeros(m.shape[:2], np.uint8)
            cv2.fillPoly(a, [np.int32(P)], 255)
            m = np.where(a[..., None] > 0, m, np.uint8(page))
        t, b, l, q = (int(size * R.uniform(0, .8)) for _ in range(4))
        m = cv2.copyMakeBorder(m, t, b, l, q, cv2.BORDER_CONSTANT, value=page)
        f = int(size * R.uniform(0, .1))
        m = cv2.copyMakeBorder(m, f, f, f, f, cv2.BORDER_CONSTANT, value=(R.randint(0, 40),) * 3)
        P = P + np.float32([l + f, t + f])
        a = np.ones(m.shape[:2], np.float32)
    if R.random() < .5:  # hard light: darker or washed out, colour cast
        g = np.float32([R.uniform(.85, 1.15) for _ in range(3)]) * R.uniform(.7, 1.9)
        m = np.clip(m * g, 0, 255).astype(np.uint8)
    h, w = m.shape[:2]
    c, ang = P.mean(0), R.uniform(-40, 40) if R.random() < .7 else R.uniform(-5, 5)
    M = np.vstack([cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1), [0, 0, 1]])
    s = size * .5
    M[0, 2] += R.uniform(min(s, W / 2), max(W - s, W / 2)) - c[0]
    M[1, 2] += R.uniform(min(s, H / 2), max(H - s, H / 2)) - c[1]
    M = np.array([[1, 0, 0], [0, 1, 0], [R.uniform(-2e-4, 2e-4), R.uniform(-2e-4, 2e-4), 1]]) @ M
    o = cv2.warpPerspective(m, M, (W, H), flags=cv2.INTER_AREA)
    a = cv2.GaussianBlur(cv2.warpPerspective(a, M, (W, H)), (0, 0), 1)[..., None]
    q = cv2.perspectiveTransform(P[None], M)[0]
    x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    full = (x2 - x1) * (y2 - y1)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < .7 * full:
        return None
    img[:] = (img * (1 - a) + o * a).astype(np.uint8)
    ys, xs = np.nonzero(a[..., 0] > .5)
    return [x1, y1, x2, y2], [xs.min(), ys.min(), xs.max(), ys.max()] if len(xs) else [0, 0, 0, 0]


def main(out, counts):
    tr, va = split_tracks(rows("Train"))
    for part, rs in (("train", tr), ("val", va), ("test", rows("Test"))):
        R = random.Random(part)
        np.random.seed(len(part))
        big = [r for r in rs if min(np.subtract(roi(r)[2:], roi(r)[:2])) >= 55]
        by = {}
        for r in big:
            by.setdefault(int(r["ClassId"]), []).append(r)
        bg = sorted((SETS / part / "images").glob("*.jpg"))
        (out / part / "images").mkdir(parents=True, exist_ok=True)
        (out / part / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(counts[part]):
            p = R.choice(bg)
            im = cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA)
            lab = [list(map(float, l.split()[1:])) for l in (SETS / part / "labels" / f"{p.stem}.txt").read_text().splitlines()]
            boxes = [[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H] for x, y, w, h in lab]
            for _ in range(R.choice([1, 1, 1, 2])):
                size = int(np.exp(R.uniform(np.log(40), np.log(700))))
                got = paste(im, R.choice(by[R.choice(sorted(by))]), R, size)
                if not got:
                    continue
                b, cover = got
                iw = lambda q: max(0, min(q[2], cover[2]) - max(q[0], cover[0])) * max(0, min(q[3], cover[3]) - max(q[1], cover[1]))  # noqa: E731
                boxes = [q for q in boxes if iw(q) < .25 * (q[2] - q[0]) * (q[3] - q[1])] + [b]
            if R.random() < .3:
                im = cv2.GaussianBlur(im, (0, 0), R.uniform(.5, 2))
            cv2.imwrite(str(out / part / "images" / f"c{i:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, R.randint(60, 95)])
            (out / part / "labels" / f"c{i:05d}.txt").write_text("".join(
                f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}\n" for a, b, c, d in boxes))
        print(part, counts[part], "close-ups", flush=True)
    g, o = SETS.as_posix(), out.as_posix()
    (out / "data.yaml").write_text(
        f"train: [{g}/train/images, {g}/train/images, {o}/train/images]\nval: [{g}/val/images, {o}/val/images]\n"
        f"test: {o}/test/images\nnames:\n  0: sign\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), dict(train=1200, val=120, test=300))

"""Classifier accuracy on the GTSRB test signs with the defects of robust.py (tilt, light, stripes, glare, blur), fixed seed.
    TSR_DATA=<folder with DataSets/ and work/> python training/classifier/robust_test.py weights.pt [other.pt]"""
import sys

import numpy as np
import torch

from data import background, load, rows, split_tracks
from model import SignNet
from robust import light, small_sign, stripes, warp
from train import logits, norm

D = "cuda"


def views(x, y):
    f = lambda v: v.clamp(0, 1) * 2 - 1  # noqa: E731
    p = lambda v: (v + 1) / 2  # noqa: E731
    plain = lambda: warp(x, 0, 0, (1, 1), 0)  # noqa: E731
    return {"clean": plain(), "tilt up to 20": warp(x, 20, .1), "tilt up to 35": warp(x, 35, .1),
            "burnt-out light": f(light(p(plain()), (1.5, 2.2))), "stripes + glare": f(stripes(p(plain()))),
            "motion blur": warp(x, 5, 0, move=.08),
            "all together": f(stripes(light(p(warp(x, 30, .1, move=.04)), (1.2, 2.))))}


@torch.no_grad()
def run(model, x):
    return torch.cat([model(b.float()).softmax(1).cpu() for b in x.split(1024)])


def main():
    xs, ys = load(rows("Test"), True)
    x48, y48 = load(rows("Test"), False)
    xv, yv = load(split_tracks(rows("Train"))[1], False)
    bg = background("test", 12, False, seed=1)
    X = norm(torch.from_numpy(xs).to(D))
    for w in sys.argv[1:]:
        m = SignNet().to(D)
        m.load_state_dict(torch.load(w))
        m.eval()
        pv = logits(m, xv).softmax(1).max(1)
        thr = float(np.quantile(pv.values.numpy()[pv.indices.numpy() == yv], .01))
        p = logits(m, x48).softmax(1).max(1)
        print(f"\n{w}\n  official test accuracy {(p.indices.numpy() == y48).mean():.4f}, kept {(p.values.numpy() >= thr).mean():.4f}, threshold {thr:.3f}")
        print(f"  background rejected {float((logits(m, bg).softmax(1).max(1).values < thr).float().mean()):.4f}")
        torch.manual_seed(7)
        for k, v in views(X, ys).items():
            q = run(m, v).max(1)
            ok, keep = q.indices.numpy() == ys, q.values.numpy() >= thr
            print(f"  {k:24s} right name {(ok & keep).mean() * 100:5.1f} %   Unknown {(~keep).mean() * 100:5.1f} %   wrong name {(~ok & keep).mean() * 100:5.1f} %")
        q = run(m, torch.cat([small_sign(b) for b in X.split(64)])).max(1).values
        print(f"  small sign in a big box  wrongly named {float((q >= thr).float().mean()) * 100:.1f} %")


if __name__ == "__main__":
    main()

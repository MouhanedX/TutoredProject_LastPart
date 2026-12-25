"""Train the GTSRB classifier with outlier exposure, so that its confidence can reject "no known class".

Outliers (background crops, half-mixed signs, colour-swapped signs) are trained towards a uniform
distribution. There is no 44th output: a sign is "Unknown" when its best probability is under a threshold.

    python training/classifier/train.py                       # final model
    python training/classifier/train.py --holdout 11,13,22,27,34,40 --name holdout   # open-set experiment
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import ROOT, background, load, rows, split_tracks
from model import SignNet
from robust import defects, small_sign

OUT = ROOT / "work" / "classifier"
DEV = "cuda"
GREY = torch.tensor([6, 32, 41, 42], device=DEV)  # colourless signs: swapping colours changes nothing


def norm(u8):  # NHWC uint8 -> NCHW float in [-1,1), same as the board input at fix point 7
    return (u8.permute(0, 3, 1, 2).float() - 128) / 128


def augment(x, size=48):
    """72x72 context crop -> random 48x48 view (the ROI is the central 1/1.5 of the crop)."""
    n, d = x.shape[0], x.device
    u = lambda a, b: torch.rand(n, device=d) * (b - a) + a  # noqa: E731
    t, s, asp = u(-12, 12) * math.pi / 180, u(.78, 1.22) / 1.5, u(.9, 1.1)
    sh = u(-.1, .1)
    c, si = torch.cos(t), torch.sin(t)
    th = torch.stack([torch.stack([c * s * asp, -si * s + sh * s, u(-.1, .1)], 1),
                      torch.stack([si * s, c * s / asp, u(-.1, .1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, (n, 3, size, size), align_corners=False), padding_mode="border",
                      align_corners=False)
    v = (x + 1) / 2
    if torch.rand(1) < .5:  # low resolution
        k = int(torch.randint(14, 40, (1,)))
        m = u(0, 1) < .5
        v[m] = F.interpolate(F.interpolate(v[m], k, mode="area"), size, mode="bilinear") if m.any() else v[m]
    gray = v.mean(1, keepdim=True)
    v = gray + (v - gray) * u(.5, 1.4)[:, None, None, None]
    mu = v.mean((1, 2, 3), keepdim=True)
    v = (v - mu) * u(.5, 1.5)[:, None, None, None] + mu * u(.45, 1.6)[:, None, None, None]
    v = v + torch.randn_like(v) * (u(0, .05) * (u(0, 1) < .5))[:, None, None, None]
    return v.clamp(0, 1) * 2 - 1


def pseudo_unknown(x, y, n):
    """Sign-like images that belong to no class."""
    i = torch.randint(len(x), (n,), device=x.device)
    a, ya = x[i].clone(), y[i]
    half = n // 2
    j = torch.randint(len(x), (half,), device=x.device)
    W = a.shape[-1]
    diff = (y[j] != ya[:half])
    vert = torch.rand(half, device=x.device) < .5
    b = x[j]
    mix_v, mix_h = a[:half].clone(), a[:half].clone()
    mix_v[..., W // 2:] = b[..., W // 2:]
    mix_h[:, :, W // 2:] = b[:, :, W // 2:]
    mixed = torch.where(vert[:, None, None, None], mix_v, mix_h)[diff]
    rest, yr = a[half:], ya[half:]
    ok = ~torch.isin(yr, GREY)
    perms = torch.tensor([[1, 2, 0], [2, 0, 1], [1, 0, 2]])
    swapped = rest[ok][:, perms[int(torch.randint(3, (1,)))]]
    return torch.cat([mixed, swapped])


@torch.no_grad()
def logits(model, x):
    model.eval()
    return torch.cat([model(norm(b.to(DEV))).float().cpu() for b in torch.from_numpy(x).split(1024)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--outliers", type=int, default=96)
    ap.add_argument("--oe-weight", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--holdout", default="")
    ap.add_argument("--name", default="final")
    ap.add_argument("--robust", action="store_true", help="half of the signs with the defects of robust.py: tilt, light, stripes, glare, blur")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    hold = [int(c) for c in a.holdout.split(",") if c]

    tr, va = split_tracks(rows("Train"))
    xt, yt = load([r for r in tr if int(r["ClassId"]) not in hold], True)
    xv, yv = load(va, False)
    known = ~np.isin(yv, hold)
    bg, bgv = background("train", 16, True), background("val", 12, False)
    print(f"train {len(xt)}  val {known.sum()}  background train {len(bg)} val {len(bgv)}", flush=True)
    X, Y = norm(torch.from_numpy(xt).to(DEV)).half(), torch.from_numpy(yt).to(DEV)
    B = norm(torch.from_numpy(bg).to(DEV)).half()

    model = SignNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=1e-3)
    steps = len(X) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps)
    best, hist = -1, []
    for ep in range(a.epochs):
        model.train()
        t0, perm, tot = time.time(), torch.randperm(len(X), device=DEV), 0.
        for k in range(steps):
            i = perm[k * a.batch:(k + 1) * a.batch]
            xk, yk = X[i].float(), Y[i]
            o = torch.cat([B[torch.randint(len(B), (a.outliers // 2,), device=DEV)].float(),
                           pseudo_unknown(xk, yk, a.outliers // 2)])
            if a.robust:
                h = len(i) // 2
                o = torch.cat([augment(o[::2]), defects(o[1::2]), small_sign(xk[:a.outliers // 2])])
                out = model(torch.cat([augment(xk[:h]), defects(xk[h:]), o]))
            else:
                out = model(torch.cat([augment(xk), augment(o)]))
            ce = F.cross_entropy(out[:len(i)], yk, label_smoothing=.05)
            oe = -F.log_softmax(out[len(i):], 1).mean()
            loss = ce + a.oe_weight * oe
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(ce.detach())
        lv = logits(model, xv)
        acc = float((lv.argmax(1).numpy() == yv)[known].mean())
        pb = logits(model, bgv).softmax(1).max(1).values
        hist.append(dict(epoch=ep + 1, train_ce=tot / steps, val_acc=acc, val_background_mean_conf=float(pb.mean())))
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), OUT / f"{a.name}.pt")
        if ep % 5 == 4 or ep == 0:
            print(f"ep {ep + 1} ce {tot / steps:.4f} val {acc:.4f} bg conf {float(pb.mean()):.3f} {time.time() - t0:.1f}s",
                  flush=True)

    model.load_state_dict(torch.load(OUT / f"{a.name}.pt"))
    np.savez(OUT / f"{a.name}.npz", **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
    res = dict(args=vars(a), n_train=len(xt), n_val=int(known.sum()), best_val_acc=best, history=hist,
               params=sum(p.numel() for p in model.parameters()))
    if hold:  # open-set: how often are never-seen sign classes rejected at the 99 %-of-known threshold?
        xs, ys = load(rows("Test"), False)
        ps = logits(model, xs).softmax(1).max(1).values.numpy()
        pv = logits(model, xv).softmax(1).max(1).values.numpy()
        unk = np.isin(ys, hold)
        res["open_set"] = {}
        for q in (.90, .95, .98, .99):
            th = float(np.quantile(pv[known], 1 - q))
            res["open_set"][f"tpr{q}"] = dict(threshold=th, test_known_kept=float((ps[~unk] >= th).mean()),
                                              unknown_rejected=float((ps[unk] < th).mean()))
        order = np.argsort(np.argsort(ps))
        n1, n0 = (~unk).sum(), unk.sum()
        res["open_set"]["auroc"] = float((order[~unk].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
        print(json.dumps(res["open_set"], indent=1))
    (ROOT / "results" / "training" / f"classifier_train_{a.name}.json").write_text(json.dumps(res, indent=1))
    print("best val acc", best)


if __name__ == "__main__":
    main()

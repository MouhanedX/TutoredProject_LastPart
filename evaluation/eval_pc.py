"""Float models on the PC: classifier, detector, full system, "unknown" rejection.   python evaluation/eval_pc.py"""
import json
import time

import numpy as np
import torch
from torchvision.ops import nms

from common import ROOT, RESULTS, classifier_sets, gtsdb, read, stat
from detector_net import RawDetector
from metrics import CONF, classifier_metrics, combined_metrics, detector_metrics, rejection
from model import SignNet
from tsr import preprocess as pp

DEV = "cuda"


def load_models(dev):
    det = RawDetector(json.load(open(ROOT / "models/detector/detector_cfg.json")))
    det.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(ROOT / "models/detector/detector.npz").items()})
    cls = SignNet()
    cls.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(ROOT / "models/classifier/classifier.npz").items()})
    return det.eval().to(dev), cls.eval().to(dev)


def decode(out, conf=.01, iou=.6, max_det=100):
    bs, ss = [], []
    for i, st in enumerate((8, 16, 32)):
        b, s = out[2 * i][0], out[2 * i + 1][0, 0].sigmoid()
        ys, xs = torch.nonzero(s >= conf, as_tuple=True)
        d = (b[:, ys, xs].T.reshape(-1, 4, 16).softmax(2) * torch.arange(16, device=b.device)).sum(2) * st
        c = torch.stack([(xs + .5) * st, (ys + .5) * st], 1)
        bs.append(torch.cat([c - d[:, :2], c + d[:, 2:]], 1))
        ss.append(s[ys, xs])
    b, s = torch.cat(bs), torch.cat(ss)
    k = nms(b, s, iou)[:max_det]
    return b[k].cpu().numpy(), s[k].cpu().numpy()


@torch.no_grad()
def probs(cls, x, dev=DEV):
    return torch.cat([cls((b.to(dev).permute(0, 3, 1, 2).float() - 128) / 128).softmax(1).cpu()
                      for b in torch.from_numpy(x).split(1024)]).numpy()


@torch.no_grad()
def run_system(det, cls, paths, thr, dev=DEV):
    out, ms = {}, dict(preprocess=[], detector=[], classifier=[], total=[])
    for p in paths:
        im = read(p)
        t = [time.perf_counter()]
        rgb, geom = pp.letterbox(im)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        t.append(time.perf_counter())
        b, s = decode(det(x.to(dev).float() / 255))
        t.append(time.perf_counter())
        b, rowsn = pp.unletterbox(b, geom, im.shape), []
        crops = [pp.cls_crop(im, q) for q in b]
        k = [i for i, c in enumerate(crops) if c is not None]
        if k:
            pr = probs(cls, np.stack([crops[i] for i in k]), dev)
            for i, q in zip(k, pr):
                c = int(q.argmax())
                rowsn.append([*map(float, b[i]), float(s[i]), c, float(q[c]), bool(q[c] >= thr)])
        t.append(time.perf_counter())
        out[p.name] = rowsn
        for n, v in zip(("preprocess", "detector", "classifier"), np.diff(t)):
            ms[n].append(v * 1e3)
        ms["total"].append((t[-1] - t[0]) * 1e3)
    return out, {k: stat(v) for k, v in ms.items()}


def main():
    det, cls = load_models(DEV)
    S, R = classifier_sets(), {}
    P = {k: probs(cls, v[0] if isinstance(v, tuple) else v) for k, v in S.items()}
    # threshold: the value that keeps 99 % of the correctly classified validation signs
    ok = P["val"].argmax(1) == S["val"][1]
    thr = float(np.quantile(P["val"].max(1)[ok], .01))
    R["classifier"] = {k: classifier_metrics(S[k][1], P[k].argmax(1)) for k in ("val", "test")}
    R["unknown"] = dict(val=rejection(P["val"].max(1), P["bg_val"].max(1), thr), test=rejection(P["test"].max(1), P["bg_test"].max(1), thr))

    paths, gt = gtsdb("val")
    run_system(det, cls, paths[:10], thr)  # warm up
    d, _ = run_system(det, cls, paths, thr)
    R["detector"], R["combined"] = dict(val=detector_metrics(d, gt, CONF)), dict(val=combined_metrics(d, gt, CONF))
    paths, gt = gtsdb("test")
    d, ms = run_system(det, cls, paths, thr)
    R["detector"]["test"], R["combined"]["test"] = detector_metrics(d, gt, CONF), combined_metrics(d, gt, CONF)
    R["latency_gpu_ms"] = ms
    dc, cc = load_models("cpu")
    run_system(dc, cc, paths[:3], thr, "cpu")
    R["latency_cpu_ms"] = run_system(dc, cc, paths[:60], thr, "cpu")[1]
    R["thresholds"] = dict(conf=CONF, unknown=thr)
    R["params"] = dict(detector=sum(p.numel() for p in det.parameters()), classifier=sum(p.numel() for p in cls.parameters()))
    (RESULTS / "pc_float.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: R[k] for k in ("unknown", "detector", "combined", "latency_gpu_ms", "thresholds")}, indent=1))
    print("classifier test", R["classifier"]["test"]["accuracy"])


if __name__ == "__main__":
    main()

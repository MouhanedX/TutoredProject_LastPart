"""INT8 models on the board on harder pictures: the official tests, then close-ups and signs with several defects
(tilt, light, stripes, glare). Fixed seed, so two sets of models can be compared.

On the board:  CONFIG=config_eval.txt ./run.sh serve
On the PC:     python training/detector/make_closeups.py work/closeups          (once; needs TSR_DATA)
               python evaluation/eval_board_defects.py work/closeups OUT.json [board address]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import classifier_sets, gtsdb  # sets the import paths
from client import Board
from data import load, rows
from eval_board import classify, mark, run_system
from metrics import CONF, classifier_metrics, combined_metrics, detector_metrics, rejection
from robust import light, stripes, warp

W, H = 1280, 752  # size of the close-ups (make_closeups.py)


def flat(m):
    return {k: v for k, v in m.items() if not isinstance(v, (list, dict))}


def closeups(folder):
    """-> (image paths, {name: [[x1, y1, x2, y2, 0] ...]})"""
    paths, gt = sorted((folder / "test/images").glob("*.jpg")), {}
    for p in paths:
        boxes = [[float(z) for z in l.split()[1:]] for l in (folder / "test/labels" / f"{p.stem}.txt").read_text().splitlines()]
        gt[p.name] = [[(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H, 0] for x, y, w, h in boxes]
    return paths, gt


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    b, R, S = Board(sys.argv[3] if len(sys.argv) > 3 else "192.168.3.1"), {}, classifier_sets()
    P = {k: classify(b, v[0] if isinstance(v, tuple) else v) for k, v in S.items()}
    # threshold: the value that keeps 99 % of the correctly classified validation signs
    thr = R["thr"] = float(np.quantile(P["val"][1][P["val"][0] == S["val"][1]], .01))
    R["cls"] = classifier_metrics(S["test"][1], P["test"][0])["accuracy"]
    R["unknown"] = rejection(P["test"][1], P["bg_test"][1], thr)

    xs, ys = load(rows("Test"), True)
    x = (torch.from_numpy(xs).permute(0, 3, 1, 2).float() - 128) / 128
    torch.manual_seed(7)
    tilt = warp(x, 35, .1)
    both = stripes(light((warp(x, 30, .1, move=.04) + 1) / 2, (1.2, 2.))).clamp(0, 1) * 2 - 1
    for name, v in (("tilt35", tilt), ("all", both)):
        c, q, _ = classify(b, (v.clamp(-1, .992) * 128 + 128).round().byte().permute(0, 2, 3, 1).numpy())
        ok, keep = c == ys, q >= thr
        R[name] = dict(right=float((ok & keep).mean()), unknown=float((~keep).mean()), wrong=float((~ok & keep).mean()))

    paths, gt = gtsdb("test")
    d, ms = run_system(b, paths)
    d = mark(d, thr)
    R["gtsdb"], R["system"], R["ms"] = flat(detector_metrics(d, gt, CONF)), combined_metrics(d, gt, CONF), ms
    paths, gt = closeups(folder)
    R["closeups"] = flat(detector_metrics(mark(run_system(b, paths)[0], thr), gt, CONF))
    out.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in R.items() if k != "ms"}, indent=1, default=float))
    b.close()


if __name__ == "__main__":
    main()

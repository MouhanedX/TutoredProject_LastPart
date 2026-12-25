"""INT8 models on the board, over the network, with the same data and metrics as eval_pc.py.
The board server must run with the low-confidence evaluation config:
    CONFIG=config_eval.txt ./run.sh serve
then  python evaluation/eval_board.py --board 192.168.3.1"""
import argparse
import json
import struct
import threading
import time

import numpy as np

from common import RESULTS, classifier_sets, gtsdb, read, stat  # sets the import paths
from client import CLASSIFY, Board
from metrics import CONF, classifier_metrics, combined_metrics, detector_metrics, rejection
from tsr import preprocess as pp


def classify(b, x, chunk=100):
    """Crops -> (class, confidence) from the board, several requests in flight; also ms per crop on the board."""
    got, ms, sem, done = {}, [], threading.Semaphore(4), threading.Event()
    n = (len(x) + chunk - 1) // chunk

    def on(ident, count, data):
        ms.append(struct.unpack_from("<f", data)[0] / count)
        got[ident] = [struct.unpack_from("<ifi", data, 4 + 12 * k)[:2] for k in range(count)]
        sem.release()
        if len(got) == n:
            done.set()

    old, b._on_classes = b._on_classes, on
    for i in range(n):
        sem.acquire()
        c = x[i * chunk:(i + 1) * chunk]
        b._send(CLASSIFY, i, len(c), pp.cls_tensor(c).tobytes())
    assert done.wait(60)
    b._on_classes = old
    r = np.array([v for i in range(n) for v in got[i]])
    return r[:, 0].astype(int), r[:, 1], float(np.mean(ms))


def run_system(b, paths):
    """Raw detections (class and confidence kept, the unknown decision is applied later)."""
    out, ms, i = {}, {}, [0]
    frames = [(p.name, read(p)) for p in paths]
    for name, im in frames:
        r = b.infer(im)
        out[name] = [[*map(float, r.boxes[k]), r.scores[k], r.classes[k], r.confs[k]] for k in range(len(r.boxes))]
        for k, v in r.ms.items():
            ms.setdefault(k, []).append(v)
    return out, {k: stat(v) for k, v in ms.items()}


def mark(d, thr):
    return {k: [[*x, x[6] >= thr] for x in v] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="192.168.3.1")
    a = ap.parse_args()
    b, S, R, P = Board(a.board), classifier_sets(), {}, {}
    R["info"] = b.info
    for k, v in S.items():
        t = time.perf_counter()
        P[k] = classify(b, v[0] if isinstance(v, tuple) else v)
        print(k, len(P[k][0]), f"{time.perf_counter() - t:.0f} s, {P[k][2]:.3f} ms per crop on the board", flush=True)
    R["classifier_ms_per_crop"] = P["test"][2]
    ok = P["val"][0] == S["val"][1]
    thr = float(np.quantile(P["val"][1][ok], .01))
    R["classifier"] = {k: classifier_metrics(S[k][1], P[k][0]) for k in ("val", "test")}
    R["unknown"] = {k: rejection(P[k][1], P["bg_" + k][1], thr) for k in ("val", "test")}
    print("unknown", R["unknown"], "test accuracy", R["classifier"]["test"]["accuracy"], flush=True)

    R["detector"], R["combined"] = {}, {}
    for part in ("val", "test"):
        paths, gt = gtsdb(part)
        d, ms = run_system(b, paths)
        d = mark(d, thr)
        R["detector"][part], R["combined"][part] = detector_metrics(d, gt, CONF), combined_metrics(d, gt, CONF)
        R["latency_ms_" + part] = ms
        print(part, R["detector"][part], R["combined"][part], flush=True)
    R["thresholds"] = dict(conf=CONF, unknown=thr)
    (RESULTS / "board_int8.json").write_text(json.dumps(R, indent=1))
    b.close()


if __name__ == "__main__":
    main()

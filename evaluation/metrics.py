"""Metrics shared by the PC and board evaluation, so both are computed by the same code."""
import numpy as np

CONF = .25  # detection threshold of every system (old, PC, board); fixed, not tuned


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(2)
    return i / (((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - i) + 1e-9)


def match(dets, gts, thr, same_class):
    """dets: {image: [[x1,y1,x2,y2,score,cls]...]}, gts: {image: [[x1,y1,x2,y2,cls]...]}. Greedy by score.
    -> list of (score, is_true_positive)."""
    out = []
    for name, g in gts.items():
        d = sorted(dets.get(name, []), key=lambda x: -x[4])
        m = iou([x[:4] for x in d], [x[:4] for x in g]) if d and g else np.zeros((len(d), len(g)))
        used = set()
        for k, x in enumerate(d):
            best, bi = thr, -1
            for j in range(len(g)):
                if j not in used and m[k, j] >= best and (not same_class or g[j][4] == x[5]):
                    best, bi = m[k, j], j
            used.add(bi) if bi >= 0 else None
            out.append((x[4], bi >= 0))
    return out


def average_precision(pairs, n_gt):
    """101-point interpolated AP (COCO)."""
    if not pairs or not n_gt:
        return 0.0
    p = sorted(pairs, key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in p])
    rec, prec = tp / n_gt, tp / np.arange(1, len(p) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean([prec[np.searchsorted(rec, r)] if r <= rec[-1] else 0 for r in np.linspace(0, 1, 101)]))


def prf(dets, gts, conf, same_class):
    """Precision / recall / F1 at IoU 0.5 for detections with score >= conf."""
    d = {k: [x for x in v if x[4] >= conf] for k, v in dets.items()}
    p = match(d, gts, .5, same_class)
    tp, n, g = sum(t for _, t in p), len(p), sum(map(len, gts.values()))
    pr, rc = tp / max(n, 1), tp / max(g, 1)
    return dict(tp=int(tp), fp=int(n - tp), fn=int(g - tp), precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9))


def detector_metrics(dets, gts, conf):
    n = sum(map(len, gts.values()))
    aps = [average_precision(match(dets, gts, t, False), n) for t in np.arange(.5, .96, .05)]
    return dict(images=len(gts), signs=n, map50=aps[0], map50_95=float(np.mean(aps)), conf=conf, **prf(dets, gts, conf, False))


def combined_metrics(dets, gts, conf):
    """Full system: a detection counts only if box (IoU>=0.5) AND class are right. "Unknown" has class -1.
    dets rows: x1,y1,x2,y2,score,top class,class conf,known"""
    ok = {k: [[*x[:5], x[5] if x[7] else -1] for x in v] for k, v in dets.items()}
    aps = []
    for c in sorted({int(g[4]) for v in gts.values() for g in v}):
        dc = {k: [x for x in v if x[5] == c] for k, v in ok.items()}
        gc = {k: [x for x in v if x[4] == c] for k, v in gts.items()}
        aps.append(average_precision(match(dc, gc, .5, False), sum(map(len, gc.values()))))
    # classifier on the boxes the detector really found
    right = total = unknown = fp = fp_unknown = 0
    for name, g in gts.items():
        d = sorted([x for x in dets.get(name, []) if x[4] >= conf], key=lambda x: -x[4])
        m = iou([x[:4] for x in d], [x[:4] for x in g]) if d and g else np.zeros((len(d), len(g)))
        used = set()
        for k, x in enumerate(d):
            j = max((j for j in range(len(g)) if j not in used and m[k, j] >= .5), key=lambda j: m[k, j], default=-1)
            if j < 0:
                fp, fp_unknown = fp + 1, fp_unknown + (not x[7])
                continue
            used.add(j)
            total, unknown = total + 1, unknown + (not x[7])
            right += bool(x[7]) and x[5] == g[j][4]
    known_only = {k: [x for x in v if x[5] >= 0] for k, v in ok.items()}
    return dict(map50_classes_present=float(np.mean(aps)), classes_present=len(aps),
                all_detections=prf(ok, gts, conf, True), known_only=prf(known_only, gts, conf, True),
                matched_boxes=total, class_accuracy_on_matched=right / max(total, 1), matched_marked_unknown=int(unknown),
                false_boxes=int(fp), false_boxes_marked_unknown=int(fp_unknown), conf=conf)


def classifier_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((43, 43), int)
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    p, r = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return dict(n=len(y), correct=int(tp.sum()), accuracy=float(tp.sum() / len(y)), macro_precision=float(p.mean()),
                macro_recall=float(r.mean()), macro_f1=float(f.mean()), per_class_recall=r.round(4).tolist(),
                per_class_f1=f.round(4).tolist(), top_confusions=sorted(
                    [[int(cm[i, j]), i, j] for i in range(43) for j in range(43) if i != j and cm[i, j]], reverse=True)[:8])


def rejection(known_conf, unknown_conf, thr):
    known_conf, unknown_conf = np.asarray(known_conf), np.asarray(unknown_conf)
    a = np.concatenate([known_conf, unknown_conf])
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]  # average ranks, so ties are handled
    n1, n0 = len(known_conf), len(unknown_conf)
    return dict(threshold=thr, known_kept=float((known_conf >= thr).mean()), unknown_rejected=float((unknown_conf < thr).mean()),
                auroc=float((rank[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)))

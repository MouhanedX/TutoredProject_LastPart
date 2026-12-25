"""Look-ahead smoothing for recorded videos.

The board works a little ahead of the playback, so the result for time t is decided when frames up to t + lookahead_s are
known. Past AND future observations of a sign are used: it appears at once with its final class, gaps are filled, short
false boxes never appear, and nothing lingers after the sign is gone. Association comes from tsr/tracker.py.
Generic: seconds and box sizes only. Settings: pc/smoother.json.
"""
import json
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .tracker import Params, Tracker


@dataclass
class SmoothParams:
    lookahead_s: float = 0.8
    memory_s: float = 1.5         # past observations used for the class
    min_hits: int = 3             # observations in [t - lookahead, t + lookahead] for a named sign
    unknown_hits: int = 6         # the same for "Unknown sign"
    unknown_s: float = 0.5        # and the time it must span
    min_density: float = 0.3      # share of frames, between its first and last observation, in which it was seen
    unknown_density: float = 0.75 # the same for "Unknown sign"
    min_votes: float = 1.2        # vote weight the winning class needs
    min_share: float = 0.6        # its share of all class votes
    switch: float = 1.5           # a shown class is replaced only by one with this times more votes
    half_life_s: float = 0.8      # age (past or future) at which a vote counts half
    box_s: float = 0.12           # time scale of the position smoothing

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


class LookaheadSmoother:
    """push() one processed frame; returns the finished frames [(t, [dict(id, box, cls, conf)])], in time order."""

    def __init__(self, params=None, tracker_params=None):
        self.p, self.tr = params or SmoothParams(), Tracker(tracker_params or Params())
        self.obs, self.cls, self.frames, self.waiting = {}, {}, deque(), deque()

    def push(self, t, boxes, scores, classes, confs, known, size=None):
        self.tr.update(t, boxes, scores, classes, confs, known, size)
        for k, j in self.tr.matched:
            self.obs.setdefault(k, deque()).append((t, np.asarray(boxes[j], float), int(classes[j]), float(confs[j]), bool(known[j])))
        self.frames.append(t)
        self.waiting.append(t)
        out = []
        while self.waiting and self.waiting[0] <= t - self.p.lookahead_s:
            out.append(self._finish(self.waiting.popleft()))
        return out

    def flush(self):
        out = [self._finish(t) for t in self.waiting]
        self.waiting.clear()
        return out

    def _finish(self, t):
        p, shown = self.p, []
        old = t - max(p.memory_s, p.lookahead_s)
        while self.frames and self.frames[0] < old:
            self.frames.popleft()
        times = np.array(self.frames)
        for k in list(self.obs):
            o = self.obs[k]
            while o and o[0][0] < old:
                o.popleft()
            if not o:
                del self.obs[k]
                self.cls.pop(k, None)
                continue
            if not o[0][0] <= t <= o[-1][0]:  # only between its observations: no start delay, no ghost
                continue
            near = [x for x in o if abs(x[0] - t) <= p.lookahead_s]
            if len(near) < p.min_hits:
                continue
            span = near[-1][0] - near[0][0]
            n = int(((times >= near[0][0]) & (times <= near[-1][0])).sum())
            if len(near) < p.min_density * n:
                continue
            c, conf = self._vote(k, o, t)
            if c < 0 and (len(near) < max(p.unknown_hits, p.unknown_density * n) or span < p.unknown_s):
                continue
            shown.append(dict(id=k, box=self._box(o, t), cls=c, conf=conf))
        return t, self._dedupe(shown)

    def _vote(self, k, o, t):
        v = {}
        for x in o:
            if x[4]:
                v[x[2]] = v.get(x[2], 0) + x[3] * .5 ** (abs(x[0] - t) / self.p.half_life_s)
        total = sum(v.values())
        best, now = max(v, key=v.get, default=-1), self.cls.get(k, -1)
        if best >= 0 and v[best] >= self.p.min_votes and v[best] >= self.p.min_share * total:
            if now in v and best != now and v[best] < self.p.switch * v[now]:
                best = now
            self.cls[k] = best
        elif now in v and v[now] >= .25 * self.p.min_votes and v[now] >= .4 * total:
            best = now
        else:
            self.cls.pop(k, None)
            return -1, 0.0
        return best, v[best] / total

    def _box(self, o, t):
        """Local linear fit of centre and log size, weighted by a Gaussian in time."""
        x = np.array([i[0] - t for i in o])
        b = np.stack([i[1] for i in o])
        y = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, np.log(np.clip(b[:, 2] - b[:, 0], 1, None)),
                             np.log(np.clip(b[:, 3] - b[:, 1], 1, None))])
        s = max(self.p.box_s, 1.2 * np.sort(np.abs(x))[min(2, len(x) - 1)])
        w = np.exp(-.5 * (x / s) ** 2)
        m, my = (w * x).sum() / w.sum(), (w[:, None] * y).sum(0) / w.sum()
        var = (w * (x - m) ** 2).sum()
        slope = (w[:, None] * (x - m)[:, None] * (y - my)).sum(0) / var if var > 1e-9 else 0
        cx, cy, lw, lh = my - slope * m
        w2, h2 = np.exp(lw) / 2, np.exp(lh) / 2
        return [float(cx - w2), float(cy - h2), float(cx + w2), float(cy + h2)]

    @staticmethod
    def _dedupe(s):
        """Two tracks of the same sign (after a lost association): keep the named / older one."""
        keep = []
        for a in sorted(s, key=lambda x: (x["cls"] < 0, x["id"])):
            A = a["box"]
            for b in keep:
                B = b["box"]
                w, h = min(A[2], B[2]) - max(A[0], B[0]), min(A[3], B[3]) - max(A[1], B[1])
                if w > 0 and h > 0 and w * h > .4 * min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1])):
                    break
            else:
                keep.append(a)
        return keep

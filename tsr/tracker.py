"""Temporal smoothing for any video: a box must persist to be shown, and its class is voted over time.

Nothing here depends on one video: times are in seconds (any frame rate), distances are relative to the box size
(any resolution), and the parameters live in pc/tracker.json.

  association : IoU with the predicted box, or centres close compared with the box size
  shown       : seen at least `min_hits` times AND in at least `min_ratio` of the frames of the last `window_s` seconds
  class       : every confident classification votes with its confidence; votes fade with half-life `half_life_s`
  Unknown     : no class has enough votes; unknown boxes must persist longer (`unknown_s`)
"""
import json
from collections import defaultdict, deque
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


@dataclass
class Params:
    iou: float = 0.25             # minimum overlap with the predicted box
    centre: float = 0.8           # or: centre distance below this x box size, with similar size
    min_hits: int = 3             # observations needed before a box is shown
    fast_hits: int = 2            # the same for a strong box (detector score >= 0.6 and a confident class)
    min_ratio: float = 0.6        # share of recent frames in which it must be seen
    window_s: float = 0.5         # length of "recent"
    hold_s: float = 0.3          # keep showing a shown box through short misses
    drop_s: float = 0.5           # forget a track not seen for this long
    half_life_s: float = 1.0      # age at which a vote counts half
    min_votes: float = 1.2        # vote weight the winning class needs
    min_share: float = 0.6        # its share of all class votes
    unknown_s: float = 0.4        # time an "Unknown sign" must have been seen before it is shown
    unknown_hits: int = 6         # and the observations it needs
    smooth: float = 0.6           # weight of the new box position (1 = no smoothing)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


class Track:
    def __init__(self, ident, t, box):
        self.id, self.box, self.vel, self.t_seen, self.t_first = ident, np.asarray(box, float), np.zeros(4), t, t
        self.hits, self.history, self.votes, self.shown = 0, deque(), defaultdict(float), False
        self.cls, self.conf, self.score, self.t_vote = -1, 0.0, 0.0, t

    def predict(self, t):
        return self.box + self.vel * (t - self.t_seen)


def iou_matrix(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(2)
    return i / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - i + 1e-9)


class Tracker:
    def __init__(self, params=None):
        self.p, self.tracks, self.next_id, self.matched = params or Params(), [], 0, []

    def _associate(self, boxes, t):
        if not self.tracks or not len(boxes):
            return {}
        pred = np.stack([k.predict(t) for k in self.tracks])
        m = iou_matrix(pred, boxes)
        size = np.sqrt(np.clip(pred[:, 2:] - pred[:, :2], 1, None).prod(1))[:, None]
        bsize = np.sqrt(np.clip(boxes[:, 2:] - boxes[:, :2], 1, None).prod(1))[None]
        c = lambda q: (q[:, :2] + q[:, 2:]) / 2  # noqa: E731
        d = np.linalg.norm(c(pred)[:, None] - c(boxes)[None], axis=2) / np.maximum(size, bsize)
        similar = np.maximum(size, bsize) / np.minimum(size, bsize) < 1.6
        s = np.where(m >= self.p.iou, 1 + m, np.where((d < self.p.centre) & similar, 1 - d, -np.inf))
        out = {}
        while np.isfinite(s).any():  # best pairs first
            i, j = np.unravel_index(int(np.argmax(s)), s.shape)
            if not np.isfinite(s[i, j]):
                break
            out[int(j)] = self.tracks[i]
            s[i, :], s[:, j] = -np.inf, -np.inf
        return out

    def update(self, t, boxes, scores, classes, confs, known, size=None):
        """One processed frame at time t (seconds of the video) -> list of shown objects:
        dict(id, box, cls (-1 = Unknown), conf, score). size = (width, height) of the frame, used to stop holding
        a box that leaves the picture."""
        p = self.p
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        pairs = self._associate(boxes, t)
        seen, self.matched = set(), []  # matched: (track id, detection index) of this frame
        for j, b in enumerate(boxes):
            k = pairs.get(j)
            if k is None:
                k = Track(self.next_id, t, b)
                self.next_id += 1
                self.tracks.append(k)
            else:
                dt = max(t - k.t_seen, 1e-3)
                new = p.smooth * b + (1 - p.smooth) * k.predict(t)
                k.vel = .5 * k.vel + .5 * np.clip((new - k.box) / dt, -4000, 4000)
                k.box = new
            k.t_seen, k.hits, k.score = t, k.hits + 1, float(scores[j])
            seen.add(k.id)
            self.matched.append((k.id, j))
            fade = .5 ** ((t - k.t_vote) / p.half_life_s)
            for c in k.votes:
                k.votes[c] *= fade
            k.t_vote = t
            if known[j]:
                k.votes[int(classes[j])] += float(confs[j])
            self._decide(k)
        out, alive = [], []
        for k in self.tracks:
            k.history.append((t, k.id in seen))
            while k.history and k.history[0][0] < t - p.window_s:
                k.history.popleft()
            if t - k.t_seen > p.drop_s:
                continue
            alive.append(k)
            ratio = sum(s for _, s in k.history) / len(k.history)
            strong = k.score >= .6 and k.conf >= .8
            need = p.unknown_hits if k.cls < 0 else p.fast_hits if strong else p.min_hits
            if k.hits >= need and ratio >= p.min_ratio and (k.cls >= 0 or k.t_seen - k.t_first >= p.unknown_s):
                k.shown = True
            elif t - k.t_seen > p.hold_s:
                k.shown = False
            if k.shown and k.id not in seen and self._gone(k, t, seen, size):
                continue
            if k.shown:
                out.append(dict(id=k.id, box=k.predict(t).astype(np.float32), cls=k.cls, conf=k.conf, score=k.score))
        self.tracks = alive
        return out

    def _gone(self, k, t, seen, size):
        """A held (not seen) box is hidden at the picture border and where another track now sees the same sign."""
        b = k.predict(t)
        if size and (b[0] < 2 or b[1] < 2 or b[2] > size[0] - 2 or b[3] > size[1] - 2):
            return True
        c, s = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1])
        return any(np.linalg.norm((o.box[:2] + o.box[2:]) / 2 - c) < s for o in self.tracks if o.id in seen)

    def _decide(self, k):
        total = sum(k.votes.values())
        c = max(k.votes, key=k.votes.get, default=-1)
        if c >= 0 and k.votes[c] >= self.p.min_votes and k.votes[c] >= self.p.min_share * total:
            k.cls, k.conf = c, k.votes[c] / total
        elif k.cls >= 0 and k.votes[k.cls] > .25 * self.p.min_votes and k.votes[k.cls] >= .4 * total:
            k.conf = k.votes[k.cls] / total  # keep the decision through short doubts
        else:
            k.cls, k.conf = -1, 0.0

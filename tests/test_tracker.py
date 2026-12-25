"""python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsr.tracker import Tracker  # noqa: E402

B = [100, 100, 140, 140]


def step(tr, t, box=B, cls=13, conf=.9, known=True):
    if box is None:
        return tr.update(t, [], [], [], [], [])
    return tr.update(t, [box], [.8], [cls], [conf], [known])


class TestTracker(unittest.TestCase):
    def test_single_frame_box_never_shown(self):
        tr = Tracker()
        self.assertEqual(step(tr, 0), [])
        for i in range(1, 30):
            self.assertEqual(step(tr, i / 30, None), [])
        self.assertEqual(tr.tracks, [])

    def test_persistent_box_shown_at_any_rate(self):
        for fps in (10, 15, 30, 60):
            tr = Tracker()
            out = [step(tr, i / fps) for i in range(4)]
            self.assertEqual(out[0], [], fps)
            self.assertEqual(out[-1][0]["cls"], 13, fps)

    def test_one_wrong_class_does_not_flicker(self):
        tr = Tracker()
        seq = [13] * 10 + [3] + [13] * 5
        shown = [o[0]["cls"] for o in (step(tr, i / 30, cls=c) for i, c in enumerate(seq)) if o]
        self.assertEqual(set(shown), {13})

    def test_class_can_change_when_evidence_changes(self):
        tr = Tracker()
        for i in range(60):
            o = step(tr, i / 30, cls=3 if i < 5 else 5)
        self.assertEqual(o[0]["cls"], 5)

    def test_unknown_waits_the_same_time_at_any_rate_then_becomes_known(self):
        for fps in (15, 30, 60):
            tr, first = Tracker(), None
            for i in range(fps):
                if step(tr, i / fps, known=False) and first is None:
                    first = i / fps
            self.assertAlmostEqual(first, .4, delta=.08)
            for i in range(4):
                o = step(tr, 1 + i / fps)
            self.assertEqual(o[0]["cls"], 13)

    def test_short_miss_is_bridged_long_miss_not(self):
        tr = Tracker()
        for i in range(10):
            step(tr, i / 30)
        self.assertEqual(len(step(tr, 10 / 30, None)), 1)
        self.assertEqual(step(tr, 1.5, None), [])

    def test_fast_growing_sign_keeps_its_track(self):
        tr, ids = Tracker(), set()
        for i in range(20):
            s, x = 20 * 1.08 ** i, 500 + 12 * i
            ids |= {o["id"] for o in step(tr, i / 20, [x - s, 300 - s, x + s, 300 + s])}
        self.assertEqual(len(ids), 1)

    def test_held_box_is_hidden_at_the_border(self):
        tr = Tracker()
        for i in range(10):
            tr.update(i / 30, [[0, 100, 40, 140]], [.8], [1], [.9], [True], (640, 384))
        self.assertEqual(tr.update(10 / 30, [], [], [], [], [], (640, 384)), [])

    def test_two_signs_stay_separate(self):
        tr = Tracker()
        for i in range(10):
            o = tr.update(i / 30, [B, [100, 150, 140, 190]], [.8, .8], [1, 2], [.9, .9], [True, True])
        self.assertEqual(sorted(x["cls"] for x in o), [1, 2])


if __name__ == "__main__":
    unittest.main()

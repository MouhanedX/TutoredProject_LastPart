"""python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsr.smoother import LookaheadSmoother  # noqa: E402

B = [100, 100, 140, 140]


def run(frames, fps=30):
    """frames: list of None or (box, class, conf, known) -> {frame index: shown objects}"""
    sm, out = LookaheadSmoother(), []
    for i, f in enumerate(frames):
        a = ([f[0]], [.8], [f[1]], [f[2]], [f[3]]) if f else ([], [], [], [], [])
        out += sm.push(i / fps, *a, (1280, 720))
    out += sm.flush()
    assert [round(t * fps) for t, _ in out] == list(range(len(frames)))  # every frame once, in order
    return [o for _, o in out]


S = (B, 13, .95, True)


class TestSmoother(unittest.TestCase):
    def test_short_false_box_never_shown(self):
        self.assertFalse(any(run([None] * 20 + [S] + [None] * 40)))

    def test_sign_shown_from_its_first_frame_with_final_class(self):
        for fps in (10, 25, 30):
            o = run([None] * 10 + [S] * 30 + [None] * 30, fps)
            self.assertEqual([len(x) for x in o], [0] * 10 + [1] * 30 + [0] * 30, fps)
            self.assertEqual({x[0]["cls"] for x in o if x}, {13})

    def test_gap_is_filled(self):
        o = run([S] * 15 + [None] * 3 + [S] * 15)
        self.assertTrue(all(len(x) == 1 for x in o))

    def test_single_wrong_class_does_not_flicker(self):
        o = run([S] * 15 + [(B, 5, .9, True)] + [S] * 15)
        self.assertEqual({x[0]["cls"] for x in o}, {13})

    def test_class_known_late_is_used_from_the_start(self):
        o = run([(B, 13, .3, False)] * 8 + [S] * 20)
        self.assertEqual({x[0]["cls"] for x in o}, {13})

    def test_position_noise_is_reduced(self):
        n = [(-1) ** i * 4 for i in range(40)]
        o = run([([100 + d, 100, 140 + d, 140], 13, .9, True) for d in n])
        x = [f[0]["box"][0] for f in o[8:32]]
        self.assertLess(max(x) - min(x), 4)  # input: 8 pixels

    def test_moving_sign_has_no_lag(self):
        o = run([([100 + 5 * i, 100, 140 + 5 * i, 140], 13, .9, True) for i in range(40)])
        for i in range(8, 32):
            self.assertAlmostEqual(o[i][0]["box"][0], 100 + 5 * i, delta=2)


if __name__ == "__main__":
    unittest.main()

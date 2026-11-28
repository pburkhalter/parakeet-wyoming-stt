"""Unit tests for splitting long recordings (voice_stt.chunks).

python -m unittest discover -s tests      (needs numpy)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_stt.chunks import chunk_bounds  # noqa: E402

RATE = 16000


def bursts(seconds, burst=4.0, pause=0.6, seed=1):
    """Noise bursts (speech-like energy) separated by quiet pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    on = (t % (burst + pause)) < burst
    return (0.2 * rng.standard_normal(t.size) * on + 0.001 * rng.standard_normal(t.size)).astype(np.float32)


class ChunkTest(unittest.TestCase):
    def check_cover(self, x, bounds, max_s):
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], x.size)
        for (a, b), (c, _) in zip(bounds, bounds[1:]):
            self.assertEqual(b, c)
        self.assertTrue(all(0 < b - a <= max_s * RATE for a, b in bounds), bounds)

    def test_short_not_split(self):
        for seconds in (0.0, 3.0, 20.0):
            x = bursts(seconds)
            self.assertEqual(chunk_bounds(x, RATE, 20.0), [(0, x.size)])

    def test_cuts_in_pauses(self):
        x = bursts(300.0)  # 5 min
        bounds = chunk_bounds(x, RATE, 20.0)
        self.check_cover(x, bounds, 20.0)
        self.assertLessEqual(len(bounds), 22)          # 300 s / at least 14 s per piece
        period = 4.6
        for _, b in bounds[:-1]:
            phase = (b / RATE) % period
            self.assertGreaterEqual(phase, 4.0 - 0.05, b / RATE)  # inside a pause (4.0..4.6 s of each period)

    def test_no_pause_still_bounded(self):
        rng = np.random.default_rng(2)
        x = (0.2 * rng.standard_normal(70 * RATE)).astype(np.float32)
        bounds = chunk_bounds(x, RATE, 20.0)
        self.check_cover(x, bounds, 20.0)
        self.assertTrue(all(b - a >= 14 * RATE for a, b in bounds[:-1]))

    def test_small_max(self):
        x = bursts(10.0, burst=1.0, pause=0.3)
        self.check_cover(x, chunk_bounds(x, RATE, 2.5), 2.5)


if __name__ == "__main__":
    unittest.main()

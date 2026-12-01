"""세 방식이 기본적인 소리를 맞히는지 확인하는 테스트.  python -m unittest"""
import unittest

import numpy as np

from pitch.methods import METHODS
from pitch.signals import SR, cents, sine, violin_like, midi_to_hz

OPEN_STRINGS = {"G3": 196.00, "D4": 293.66, "A4": 440.00, "E5": 659.26}


class TestMethods(unittest.TestCase):
    def check(self, x, truth, tol_cents, frame_len=2048):
        frame = x[4096: 4096 + frame_len]
        for name, detect in METHODS.items():
            with self.subTest(method=name, truth=truth):
                err = cents(detect(frame, SR), truth)
                self.assertLess(abs(err), tol_cents, f"{name}: {err:.1f} cents")

    def test_sine_open_strings(self):
        for f in OPEN_STRINGS.values():
            self.check(sine(f, 0.5), f, tol_cents=5)

    def test_violin_like_open_strings(self):
        for f in OPEN_STRINGS.values():
            x, _ = violin_like(f, 0.5)
            self.check(x, f, tol_cents=10)

    def test_silence_returns_zero_or_no_crash(self):
        frame = np.zeros(2048)
        for name, detect in METHODS.items():
            with self.subTest(method=name):
                self.assertGreaterEqual(detect(frame, SR), 0.0)

    def test_cents(self):
        self.assertAlmostEqual(cents(880, 440), 1200)
        self.assertAlmostEqual(cents(midi_to_hz(70), midi_to_hz(69)), 100)


if __name__ == "__main__":
    unittest.main()

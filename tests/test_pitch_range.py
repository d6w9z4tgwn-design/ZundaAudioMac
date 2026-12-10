import unittest

import numpy as np

from zundaaudiomac.pitch import ZUNDAMON_BAND, correct_octaves, range_plan
from zundaaudiomac.pitch_shift import shift
from zundaaudiomac.models import Voice


class PitchRangeTest(unittest.TestCase):
    def test_periodicity_corrects_high_octave_without_changing_real_midrange(self):
        time = np.arange(32000) / 16000
        hz = np.full(201, 660.0, dtype=np.float32)
        for target in (660, 1320):
            audio = np.sin(2 * np.pi * target * time).astype(np.float32)
            fixed = correct_octaves(audio, hz)
            np.testing.assert_allclose(fixed[8:-8], target)

    def test_never_fills_an_unvoiced_silent_gap(self):
        time = np.arange(32000) / 16000
        audio = np.sin(2 * np.pi * 65 * time).astype(np.float32)
        hz = np.full(201, 65.0, dtype=np.float32)
        hz[99:102] = 0
        np.testing.assert_allclose(correct_octaves(audio, hz)[99:102], 65.0)
        audio[15200:16800] = 0
        self.assertTrue(np.all(correct_octaves(audio, hz)[99:102] == 0))

    def test_range_plan_ignores_normal_and_transient_notes(self):
        hz = np.r_[np.full(20, 220), np.full(3, 65), np.full(20, 220),
                   np.full(20, 65), np.full(20, 86), np.full(20, 110),
                   np.full(20, 880), np.full(20, 580)]
        plan = range_plan(hz)
        self.assertTrue(np.all(plan[:43] == 0))
        self.assertTrue(np.all(plan[43:83] == 24))
        self.assertTrue(np.all(plan[83:103] == 12))
        self.assertTrue(np.all(plan[103:123] == -12))
        self.assertTrue(np.all(plan[123:] == 0))

    def test_bundled_model_conditions_sustained_660_hz_but_keeps_ordinary_high_notes(self):
        hz = np.repeat([550., 660., 615., 570.], 20)
        np.testing.assert_array_equal(range_plan(hz)[10::20], [0, -12, -12, 0])

    def test_zundamon_targets_a3_to_d5_and_preserves_small_edge_vibrato(self):
        low, high = ZUNDAMON_BAND
        notes = np.array([43., 110., 196., low, 440., high, 660., 1320., 1600.])
        selected = range_plan(np.repeat(notes, 20))[10::20]
        np.testing.assert_array_equal(selected, [36, 12, 12, 0, 0, 0, -12, -19, -24])
        conditioned = notes * 2. ** (selected / 12)
        self.assertTrue(np.all((conditioned >= low) & (conditioned <= high)))
        movement = .015 * np.sin(2 * np.pi * np.arange(100) / 20)
        for edge in ZUNDAMON_BAND:
            np.testing.assert_array_equal(range_plan(edge * (1 + movement)), 0)

    def test_rubberband_preserves_length_and_reverses_pitch(self):
        rate = 40000
        time = np.arange(rate) / rate
        x = (.1 * np.sin(2 * np.pi * 300 * time)).astype(np.float32)
        shifted = shift(x, rate, 2)
        restored = shift(shifted, rate, 0.5)
        for wave, target in ((shifted, 600), (restored, 300)):
            self.assertEqual(wave.shape, x.shape)
            self.assertTrue(np.isfinite(wave).all())
            spectrum = abs(np.fft.rfft(wave * np.hanning(len(wave))))
            self.assertAlmostEqual(np.argmax(spectrum), target, delta=3)
        plan = np.zeros(100, dtype=np.int8)
        plan[20:40] = 12
        result = Voice._shift_pitch_segments(x, rate, plan)
        np.testing.assert_array_equal(result[:8000], x[:8000])
        np.testing.assert_array_equal(result[16000:], x[16000:])

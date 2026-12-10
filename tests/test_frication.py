import unittest

import numpy as np
from scipy import signal

from zundaaudiomac.frication import confidence, feature_protection, rebalance
from zundaaudiomac.pipeline import VOCAL_PRESENCE_GAIN


def noise(rate, low, high, seed=15):
    band = signal.butter(3, (low, high), btype="bandpass", fs=rate, output="sos")
    return (.1 * signal.sosfilt(band, np.random.default_rng(seed).normal(size=rate))).astype(np.float32)


class FricationTest(unittest.TestCase):
    def test_both_fricative_regions_and_periodic_rejection(self):
        rate = 16000
        for edges in ((2400, 3800), (4700, 6900)):
            detected = confidence(noise(rate, *edges))
            self.assertGreater(np.median(detected[5:-5]), .16)
        harmonic = (.1 * np.sin(2 * np.pi * 3200 * np.arange(rate) / rate)).astype(np.float32)
        self.assertEqual(np.max(confidence(harmonic)[5:-5]), 0)
        self.assertEqual(np.max(confidence(np.zeros(rate, dtype=np.float32))), 0)

    def test_feature_protection_keeps_voiced_and_scalar_unvoiced_semantics(self):
        risk = np.array([0, .95, .95, .4], np.float32)
        pitch = np.array([0, 0, 220, 0], np.float32)
        curve = feature_protection(risk, pitch)
        self.assertAlmostEqual(curve[0], .33)
        self.assertLess(curve[1], .08)
        self.assertEqual(curve[2], 1)
        self.assertTrue(curve[1] < curve[3] < curve[0])

    def test_fallback_does_not_use_source_phase(self):
        rate = 48000
        dry = noise(rate, 4000, 6200)
        out = np.zeros(rate, np.float32)
        frames = np.ones(100, np.float32)
        voiced = np.zeros(100, bool)
        with_noise = rebalance(out, dry, rate, frames, voiced, allow_noise=True)
        opposite = rebalance(out, -dry, rate, frames, voiced, allow_noise=True)
        np.testing.assert_array_equal(with_noise, opposite)
        self.assertGreater(np.linalg.norm(with_noise), 0)
        self.assertLess(abs(np.corrcoef(with_noise, dry)[0, 1]), .08)
        np.testing.assert_array_equal(rebalance(out, dry, rate, frames, voiced), out)
        self.assertAlmostEqual(20 * np.log10(VOCAL_PRESENCE_GAIN), 4)

    def test_no_changes_without_frication_and_attacks_are_bounded(self):
        rate = 48000
        wet = noise(rate, 7800, 10400)
        dry = .25 * wet
        score = np.zeros(100, np.float32)
        voiced = np.ones(100, bool)
        np.testing.assert_array_equal(rebalance(wet, dry, rate, score, voiced, True), wet)
        score[20:35] = 1
        voiced[20:35] = False
        # Supply a true voiced reference outside the sibilant, so analysis
        # does not equate the overly loud frication with the intended gain.
        dry[:rate//10] = wet[:rate//10]
        dry[rate*4//10:] = wet[rate*4//10:]
        output = rebalance(wet, dry, rate, score, voiced, False)
        middle = slice(rate*24//100, rate*31//100)
        self.assertLess(np.linalg.norm(output[middle]), .8 * np.linalg.norm(wet[middle]))
        np.testing.assert_array_equal(output[:rate//10], wet[:rate//10])

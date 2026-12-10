import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from zundaaudiomac.config import Audio
from zundaaudiomac.matching import VocalMatcher, loudness, song_boundaries
from zundaaudiomac.pipeline import Pipeline, SingerTracker
from zundaaudiomac.room import ANALYSIS_RATE, dereverb_loss

RATE = 48000


def tone(frequency, seconds=2):
    time = np.arange(round(RATE * seconds)) / RATE
    return np.sin(2 * np.pi * frequency * time).astype(np.float32)


class MatchingTest(unittest.TestCase):
    def test_dereverb_loss_separates_lost_voice_from_quiet_tails(self):
        wave = .10 * tone(220)
        source = np.repeat(wave[:, None], 2, axis=1)
        source[-RATE:] *= .005
        removed = source.copy()
        removed[-RATE:] = 0
        self.assertAlmostEqual(dereverb_loss(source, removed, RATE), 0)
        self.assertAlmostEqual(dereverb_loss(source, .01 * source, RATE), 40, places=4)

    def test_dereverb_fallback_passes_vocals_into_rvc_without_mixing_original(self):
        wave = .1 * tone(220, 1)
        original = np.repeat(wave[:, None], 2, axis=1)
        silence = np.zeros_like(original)
        pipe = Pipeline.__new__(Pipeline)
        pipe.audio = Audio(window_seconds=1, overlap_seconds=.2)
        pipe.rate = RATE
        pipe.separator = SimpleNamespace(split=lambda *_: {"vocals": original, "instrumental": silence})
        pipe.dereverb = SimpleNamespace(split=lambda *_: {"dry": .001 * original})
        pipe.ensemble = pipe.duet = pipe.karaoke = pipe.split_singers = None
        pipe.floor = 10 ** (-48 / 20)
        pipe.vocal_gain = pipe.instrumental_gain = 1
        pipe.tracker = SingerTracker(pipe.audio.overlap)
        pipe.matchers = {}
        convert = Mock(return_value=(np.zeros_like(wave), np.zeros(100, dtype=bool)))
        pipe.voice = SimpleNamespace(convert=convert)
        with patch("zundaaudiomac.matching.estimate_room") as estimate:
            np.testing.assert_array_equal(pipe.process(original), silence)
        estimate.assert_not_called()
        np.testing.assert_allclose(convert.call_args.args[0], wave)
        self.assertFalse(convert.call_args.kwargs["dry_frication_reference"])
        self.assertTrue(pipe.details["dereverb_guard"][1]["bypassed"])

    def test_k_weighting_at_standard_anchor_for_both_rates(self):
        for rate in (48000, 44100):
            x = np.sin(2 * np.pi * 997 * np.arange(2 * rate) / rate).astype(np.float32)
            self.assertAlmostEqual(loudness(x, rate), -3.01, delta=.02)

    def test_ref_levels_and_stereo_pan_for_independent_singers(self):
        wave_a = tone(223)
        wave_b = tone(319)
        ref_a = wave_a[:, None] * np.array([.15, .075], dtype=np.float32)
        ref_b = wave_b[:, None] * np.array([.026, .035], dtype=np.float32)
        a, _ = VocalMatcher(RATE, RATE, RATE).render(.07 * wave_a, ref_a, ref_a, None, -24)
        b, _ = VocalMatcher(RATE, RATE, RATE).render(.08 * wave_b, ref_b, ref_b, None, -24)
        reference_difference = loudness(ref_a, RATE) - loudness(ref_b, RATE)
        self.assertAlmostEqual(loudness(a, RATE) - loudness(b, RATE), reference_difference, delta=.25)
        self.assertAlmostEqual(np.linalg.norm(a[:, 1]) / np.linalg.norm(a[:, 0]), .50, delta=.02)

    def test_low_confidence_room_never_routes_original_residual(self):
        wave = .12 * tone(220)
        dry = np.repeat(wave[:, None], 2, axis=1)
        delay = RATE // 40
        wet = np.roll(dry * .25, delay, axis=0)
        wet[:delay] = 0
        t = np.arange(ANALYSIS_RATE) / ANALYSIS_RATE
        rng = np.random.default_rng(71)
        impulse = rng.standard_normal((len(t), 2)).astype(np.float32)
        impulse *= np.exp(-np.log(1000) * np.maximum(t - .025, 0) / .6)[:, None]
        impulse[t < .025] = 0
        with patch("zundaaudiomac.room._transfer", return_value=(impulse, .25, .5, 3)):
            candidate, info = VocalMatcher(RATE, RATE, RATE).render(
                np.zeros_like(wave), dry, dry + wet, wet, -24,
            )
        self.assertEqual(info["method"], "parametric")
        np.testing.assert_array_equal(candidate, np.zeros_like(dry))

    def test_silent_reference_suppresses_synthesizer_bleed(self):
        wave = tone(202)
        silent = np.zeros((len(wave), 2), np.float32)
        painted, _ = VocalMatcher(RATE, RATE, RATE).render(.004 * wave, silent, silent, None, -24)
        np.testing.assert_array_equal(painted, silent)

    def test_long_gaps_reset_and_short_pauses_do_not(self):
        part = tone(220)
        quiet = np.zeros(round(RATE * 1.4), dtype=np.float32)
        short = np.zeros(round(RATE * .4), dtype=np.float32)
        mixture = np.concatenate((part, short, part, quiet, part))
        stretch = np.repeat(mixture[:, None], 2, axis=1)
        self.assertEqual(song_boundaries(stretch, RATE), [round(RATE * 5.8)])

    def test_saved_history_is_cut_at_the_next_hop(self):
        wave = .10 * tone(202, 3)
        dry = np.repeat(wave[:, None], 2, axis=1)
        matcher = VocalMatcher(RATE, 2 * RATE, RATE)
        first, _ = matcher.render(wave, dry, dry, None, -24)
        expected = matcher.history.copy()
        self.assertEqual(len(expected), int(1.5 * RATE))
        next_wave = wave[2 * RATE:]
        carried, _ = matcher.render(next_wave, dry[2 * RATE:], dry[2 * RATE:], None, -24)
        np.testing.assert_allclose(first[-RATE + 500:-500], carried[500:-500], atol=2e-4)

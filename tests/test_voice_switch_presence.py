from queue import SimpleQueue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from zundaaudiomac.audio import mix_with_headroom
from zundaaudiomac.matching import masking_eq, widen_room
from zundaaudiomac.pitch import range_plan
from zundaaudiomac.realtime import apply_voice_request
from zundaaudiomac.voice_models import _inspect


class VoiceSwitchTest(unittest.TestCase):
    def test_structure_from_weights_and_config(self):
        config = [0] * 18
        config[12] = [12, 10, 2, 2]
        config[-1] = "48k"
        checkpoint = {"config": config, "weight": {"enc_p.emb_phone.weight": np.zeros((192, 768)),
                      "emb_g.weight": np.zeros((2, 256)), "enc_p.emb_pitch.weight": True}}
        params, meta = _inspect(checkpoint)
        self.assertEqual((params[-3], params[-1]), (2, 48000))
        self.assertEqual(meta, dict(rate=48000, dimension=768, version="v2", f0=True))
        checkpoint["weight"]["enc_p.emb_phone.weight"] = np.zeros((192, 256))
        with self.assertRaisesRegex(ValueError, "v1"):
            _inspect(checkpoint)
        checkpoint["weight"]["enc_p.emb_phone.weight"] = np.zeros((192, 768))
        del checkpoint["weight"]["enc_p.emb_pitch.weight"]
        with self.assertRaisesRegex(ValueError, "F0"):
            _inspect(checkpoint)

    def test_switch_uses_latest_request_and_reports_failure(self):
        voice = SimpleNamespace(key="old", name="Old voice")
        pipeline = SimpleNamespace(voice=SimpleNamespace(model=voice), select_voice=Mock(side_effect=ValueError("bad")))
        requests = SimpleQueue()
        requests.put("obsolete")
        requests.put("invalid")
        emit = Mock()
        apply_voice_request(pipeline, requests, emit)
        pipeline.select_voice.assert_called_once_with("invalid")
        emit.assert_called_once_with({"voice_error": "bad", "active_voice": "old"})

    def test_external_band_keeps_normal_notes(self):
        notes = np.repeat([70., 220., 800., 0.], 30)
        self.assertEqual(range_plan(notes, (140, 450))[16:110:30].tolist(), [12, 0, -12, 0])
        np.testing.assert_array_equal(range_plan(notes, None), 0)


class PresenceTest(unittest.TestCase):
    def test_mixing_preserves_backing_and_stereo_headroom(self):
        backing = np.tile([.62, -.24], (1000, 1)).astype(np.float32)
        vocals = np.tile([.64, .34], (1000, 1)).astype(np.float32)
        mixed, reduction = mix_with_headroom(backing, vocals, 48000)
        self.assertLessEqual(abs(mixed).max(), .950001)
        self.assertGreater(reduction, 0)
        np.testing.assert_allclose((mixed - backing)[:, 0] / vocals[:, 0],
                                   (mixed - backing)[:, 1] / vocals[:, 1], atol=1e-7)
        np.testing.assert_array_equal(mix_with_headroom(backing, vocals * 0, 48000)[0], backing)
        self.assertEqual(mix_with_headroom(backing, vocals * .1, 48000)[1], 0)

    def test_masking_only_with_voiced_evidence(self):
        rate = 48000
        t = np.arange(rate) / rate
        singer = .10 * np.sin(t * 2 * np.pi * 1750) + .12 * np.sin(t * 2 * np.pi * 400)
        music = .1 * np.sin(t * 2 * np.pi * 1800)
        backing = np.column_stack([music, -music])
        with_voice = masking_eq(singer, backing, rate, np.ones(100, bool))
        self.assertGreater(with_voice[4], .2)
        self.assertEqual(with_voice[-1], 0)
        np.testing.assert_array_equal(masking_eq(singer, backing, rate, np.zeros(100, bool)), 0)

    def test_widening_keeps_energy_and_predelay(self):
        rate = 48000
        t = np.arange(rate // 2) / rate
        mono = np.random.default_rng(8).normal(size=len(t)) * np.exp(-t * 9) * (t >= .026)
        ir = np.column_stack((mono, mono)).astype(np.float32)
        wide = widen_room(ir, rate, {"predelay_ms": 26, "confidence": .9})
        self.assertAlmostEqual(float(np.sum(wide**2) / np.sum(ir**2)), 1, places=5)
        np.testing.assert_array_equal(wide[t < .055, 0], wide[t < .055, 1])
        self.assertGreater(np.linalg.norm(wide[:, 0] - wide[:, 1]), 0)


if __name__ == "__main__":
    unittest.main()

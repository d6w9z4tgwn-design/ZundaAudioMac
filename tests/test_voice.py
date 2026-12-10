from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from zundaaudiomac.models import Voice


class PitchContourTest(unittest.TestCase):
    def test_uses_loaded_rmvpe_and_preserves_unvoiced_frames(self):
        voice = Voice.__new__(Voice)
        predictor = Mock()
        predictor.infer_from_audio.return_value = np.array([0.0, 110.0, 220.0], dtype=np.float32)
        voice.engine = SimpleNamespace(
            rmvpe_model=predictor,
            pipeline=SimpleNamespace(
                f0_mel_min=1127 * np.log1p(50 / 700),
                f0_mel_max=1127 * np.log1p(1100 / 700),
            ),
        )
        voice.pitch = 0
        audio = np.zeros(480, dtype=np.float32)
        coarse, hz = voice.pitch_contour(audio)
        predictor.infer_from_audio.assert_called_once_with(audio, thred=0.03)
        np.testing.assert_array_equal(hz, [0, 110, 220])
        self.assertEqual(coarse[0], 1)
        self.assertTrue(1 < coarse[1] < coarse[2] <= 255)

        voice.pitch = 12
        _, shifted = voice.pitch_contour(audio)
        np.testing.assert_array_equal(shifted, [0, 220, 440])

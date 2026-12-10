from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import mlx.core as mx
import numpy as np

from zundaaudiomac.models import Roformer


class RoformerSilenceTest(unittest.TestCase):
    def test_keeps_tiles_with_audio_and_preserves_overlap_add(self):
        stage = Roformer.__new__(Roformer)
        stage.rate = 4
        run = Mock(side_effect=lambda batch: batch * 2 + mx.where(mx.any(batch), .125, 0))
        backend = SimpleNamespace(
            override_model_segment_size=False, experimental_vectorized_chunking=False,
            experimental_roformer_static_compiled_demix=False,
            _fixed_batch_compiled_forward=False, batch_size=1, overlap=1,
            model_type="mel_band_roformer", model=SimpleNamespace(num_stems=1),
            model_data={"inference": {"dim_t": 3}, "model": {"stft_hop_length": 2},
                        "training": {"target_instrument": "dry"}},
            model_run=run, _chunk_starts=lambda *_: [0, 2],
        )
        stage.model = backend

        def demix(audio):
            output = np.zeros_like(audio)
            total = np.zeros(audio.shape[-1], np.float32)
            weights = np.array([.2, .8, .8, .2], dtype=np.float32)
            for pos in (0, 2):
                region = slice(pos, pos + 4)
                output[:, region] += np.array(backend.model_run(mx.array(audio[None, :, region]))[0]) * weights
                total[region] += weights
            return output / total

        backend._demix_mlx = demix
        samples = np.zeros((2, 6), np.float32)
        samples[:, 4] = .125
        reference = demix(samples)
        run.reset_mock()
        np.testing.assert_array_equal(stage._demix(samples), reference)
        self.assertEqual(run.call_count, 1)
        self.assertIs(backend.model_run, run)

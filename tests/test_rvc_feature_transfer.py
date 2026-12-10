from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from zundaaudiomac.config import load
from zundaaudiomac.voice_models import _add_vendor


class RVCFeatureTransferTest(unittest.TestCase):
    def test_preserve_voiced_lookup_and_unvoiced_protection(self):
        import mlx.core as mx

        _, models = load(Path(__file__).resolve().parents[1] / "config/live.toml")
        _add_vendor(models)
        from rvc_mlx.infer.pipeline_mlx import PipelineMLX

        features = np.array([[[1, 2], [3, 4]]], dtype=np.float32)
        pipeline = SimpleNamespace(window=160, hubert_model=lambda _: mx.array(features))
        vectors = np.full((8, 2), 9, dtype=np.float32)
        neighbors = np.stack((np.arange(8), np.full(8, -1))).astype(np.int64)
        index = SimpleNamespace(search=lambda features, k: (np.ones((2, 8), np.float32), neighbors))
        pitch = np.array([10, 1, 20, 1])
        hz = np.array([200, 0, 300, 0], dtype=np.float32)
        curve = np.full(4, .25, dtype=np.float32)

        def process(candidate):
            def infer(data, _, discrete, continuous, speaker):
                np.testing.assert_array_equal(np.array(discrete)[0], pitch)
                np.testing.assert_array_equal(np.array(continuous)[0], hz)
                return data[:, :, :1], None, None

            return PipelineMLX.voice_conversion(
                pipeline, None, SimpleNamespace(infer=infer), 0, np.zeros(640, np.float32),
                pitch, hz, candidate, vectors, .5, "v2", .33, protect_curve=curve,
            )

        np.testing.assert_array_equal(process(index), [5, 2, 3, 3])
        np.testing.assert_array_equal(process(None), [1, 1, 3, 3])

from pathlib import Path
import unittest

import numpy as np

from zundaaudiomac.config import load
from zundaaudiomac.voice_models import _add_vendor


class RVCRelativeAttentionTest(unittest.TestCase):
    def test_compact_inference_matches_dense_relative_attention(self):
        import mlx.core as mx

        _, models = load(Path(__file__).resolve().parents[1] / "config/live.toml")
        _add_vendor(models)
        from rvc_mlx.lib.mlx.attentions import MultiHeadAttention

        for length, heads_share in ((5, True), (41, True), (65, False)):
            with self.subTest(length=length, heads_share=heads_share):
                layer = MultiHeadAttention(16, 16, 2, window_size=4, heads_share=heads_share)
                q, k, v = (mx.random.normal((2, length, 16)) for _ in range(3))
                mask = (mx.arange(length) < length - 2).reshape(1, 1, 1, length)
                layer.train()
                dense = [np.array(x) for x in layer.attention(q, k, v, mask)]
                layer.eval()
                compact = layer.attention(q, k, v, mask)
                for expected, actual in zip(dense, compact):
                    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-5, atol=2e-6)

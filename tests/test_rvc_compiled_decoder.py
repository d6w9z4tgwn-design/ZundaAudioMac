from pathlib import Path
import unittest

import mlx.core as mx
import numpy as np

from zundaaudiomac.config import load
from zundaaudiomac.voice_models import _add_vendor


class CompiledDecoderTest(unittest.TestCase):
    def test_compiled_residual_block_preserves_samples_and_mask(self):
        _, models = load(Path(__file__).resolve().parents[1] / "config/live.toml")
        _add_vendor(models)
        from rvc_mlx.lib.mlx.residuals import ResBlock

        block = ResBlock(16)
        block.eval()
        x = mx.random.normal((1, 128, 16))
        mask = (mx.arange(128) < 100).reshape(1, 128, 1)
        unmasked, masked = (np.array(block(x, m)) for m in (None, mask))
        block.prepare_inference()
        np.testing.assert_allclose(np.array(block(x)), unmasked, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.array(block(x, mask)), masked)

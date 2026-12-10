import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from zundaaudiomac.roformer_linear import _trim_hidden, _trim_projection


class CompactProjectionTests(unittest.TestCase):
    def test_preserves_bias_only_row_and_small_nonzero_weight(self):
        layers = [nn.Linear(4, 5)]
        layers[0].weight = mx.array([[1., 0., 0., 0.], [0., 0., 1e-15, 0.],
                                     [0.] * 4, [0.] * 4, [0.] * 4])
        layers[0].bias = mx.array([0., 0., 2., 0., 0.])
        x = mx.ones((2, 3, 4))
        reference = np.asarray(layers[0](x))
        _trim_projection(layers, 0)
        self.assertEqual(layers[0].weight.shape, (3, 3))
        np.testing.assert_array_equal(layers[0](x), reference)

    def test_group_width_preserves_each_bands_hidden_channels(self):
        pairs = [(nn.Linear(2, 4), nn.Linear(4, 2)) for _ in range(2)]
        for index, (left, right) in enumerate(pairs):
            left.weight = mx.zeros((4, 2))
            left.bias = mx.array([1., float(index), 0., 2.])
            right.weight = mx.array([[1., 1., 1., 0.]] * 2)
        x = mx.ones((4, 2))
        reference = [np.asarray(right(mx.tanh(left(x)))) for left, right in pairs]
        _trim_hidden(pairs)
        for (left, right), expected in zip(pairs, reference):
            self.assertEqual(right.weight.shape, (2, 2))
            np.testing.assert_array_equal(right(mx.tanh(left(x))), expected)


    def test_norm_reduction_with_checkpoint_padding(self):
        # Dereverb has 128 live channels in a 256-wide residual. Its norm
        # keeps the learned 256-wide scale when summing the narrower tensor.
        from mlx_audio_separator.separator.models.roformer.bs_roformer import L2Norm

        wide, compact = L2Norm(256), L2Norm(256)
        compact.weight = wide.weight[:128]
        x = mx.array(np.random.default_rng(67).normal(size=(2, 59, 128)), dtype=mx.float32)
        for scale in (0., 1e-15, 1., 1e5):
            data = x * scale
            padded = mx.pad(data, [(0, 0), (0, 0), (0, 128)])
            np.testing.assert_array_equal(compact(data), wide(padded)[..., :128])

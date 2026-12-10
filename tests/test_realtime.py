from types import SimpleNamespace
import unittest

import numpy as np

from zundaaudiomac.config import Audio
from zundaaudiomac.realtime import Bridge


TIMES = SimpleNamespace(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0)


class PlaybackBufferTest(unittest.TestCase):
    def setUp(self):
        self.audio = Audio(window_seconds=1, overlap_seconds=.2, headroom_seconds=0)
        self.bridge = Bridge(self.audio, reserve_seconds=0)

    def capture(self, data):
        self.bridge.capture(data, len(data), TIMES, None)

    def playback(self, count):
        data = np.empty((count, 2), dtype=np.float32)
        self.bridge.playback(data, count, TIMES, None)
        return data

    def test_full_output_queue_does_not_consume_input(self):
        pcm = np.full((self.audio.hop, 2), .25, dtype=np.float32)
        incoming = np.full((self.audio.window, 2), .8, dtype=np.float32)
        for i in range(2):
            self.bridge.publish(pcm, 0, float(i))
        self.capture(incoming)
        window = np.empty_like(incoming)
        self.assertIsNone(self.bridge.take(window))
        self.assertEqual(self.bridge.input.size, self.audio.window)
        np.testing.assert_array_equal(self.playback(self.audio.hop), pcm)
        self.assertIsNotNone(self.bridge.take(window))
        np.testing.assert_array_equal(window, incoming)
        self.assertEqual(self.bridge.stats()["dropped_output_frames"], 0)

    def test_input_overrun_keeps_recency_and_plays_queued_or_inflight_pcm(self):
        old = np.full((128, 2), .3, dtype=np.float32)
        inflight = np.full((128, 2), .5, dtype=np.float32)
        self.bridge.publish(old, 0, 0.0)
        capacity = len(self.bridge.input.data)
        full = np.linspace(-1, 1, capacity, dtype=np.float32)
        original = np.column_stack([full, -full])
        self.capture(original)
        self.capture(np.zeros((128, 2), dtype=np.float32))
        self.assertEqual(self.bridge.generation, 1)
        dropped = self.audio.sample_rate // 4
        self.assertEqual(self.bridge.dropped_frames, dropped)
        self.bridge.publish(inflight, 0, 0.1)
        np.testing.assert_array_equal(self.playback(len(old) + len(inflight)), np.concatenate([old, inflight]))
        window = np.empty((self.audio.window, 2), dtype=np.float32)
        self.assertIsNotNone(self.bridge.take(window))
        np.testing.assert_array_equal(window, original[dropped:dropped + self.audio.window])

    def test_missing_frames_count_the_entire_gap(self):
        self.bridge = Bridge(self.audio, reserve_seconds=.25)
        pcm = np.full((128, 2), .3, dtype=np.float32)
        np.testing.assert_array_equal(self.playback(128), 0)
        self.assertEqual(self.bridge.underruns, 0)
        self.bridge.publish(pcm, 0, 0.0)
        np.testing.assert_array_equal(self.playback(self.audio.sample_rate // 4), 0)
        np.testing.assert_array_equal(self.playback(128), pcm)
        self.playback(64)
        self.playback(128)
        self.assertEqual(self.bridge.underruns, 192)
        self.bridge.publish(pcm, 0, 0.1)
        np.testing.assert_array_equal(self.playback(128), pcm)
        self.assertEqual(self.bridge.underruns, 192)
        self.assertEqual(self.bridge.reserve_frames, self.audio.sample_rate // 4)
        self.assertEqual(self.bridge.rebuffer_events, 1)

    def test_contended_capture_pads_only_the_lost_frames(self):
        prefix = np.full((self.audio.window - 256, 2), .25, dtype=np.float32)
        other = np.full((128, 2), .75, dtype=np.float32)
        self.capture(prefix)
        with self.bridge.input_lock:
            self.capture(other)
        self.capture(other)
        window = np.empty((self.audio.window, 2), dtype=np.float32)
        self.assertIsNotNone(self.bridge.take(window))
        np.testing.assert_array_equal(window[:-256], prefix)
        np.testing.assert_array_equal(window[-256:-128], 0)
        np.testing.assert_array_equal(window[-128:], other)
        self.assertEqual(self.bridge.stats()["dropped_input_frames"], 128)
        self.assertEqual(self.bridge.generation, 0)

    def test_device_gap_survives_a_contended_capture(self):
        prefix = np.full((128, 2), .25, dtype=np.float32)
        self.capture(prefix)
        with self.bridge.input_lock:
            overflow = SimpleNamespace(input_overflow=True, input_underflow=False)
            self.bridge.capture(prefix, len(prefix), TIMES, overflow)
        self.capture(prefix)
        self.assertEqual(self.bridge.generation, 1)
        self.assertEqual(self.bridge.input.size, len(prefix))
        self.assertEqual(self.bridge.stats()["input_device_statuses"], 1)

    def test_slow_first_window_extends_the_startup_reserve_once(self):
        pcm = np.full((128, 2), .3, dtype=np.float32)
        self.bridge.publish(np.zeros_like(pcm), 0, 0.0, compute_seconds=.01)
        self.assertFalse(self.bridge.has_published)
        self.bridge.publish(pcm, 0, 0.0, compute_seconds=.9)
        expected = round(.3 * self.audio.sample_rate)
        self.assertEqual(self.bridge.reserve_frames, expected)
        np.testing.assert_array_equal(self.playback(expected), 0)
        np.testing.assert_array_equal(self.playback(len(pcm)), pcm)
        self.bridge.publish(pcm, 0, 0.1, compute_seconds=2)
        np.testing.assert_array_equal(self.playback(len(pcm)), pcm)
        self.assertEqual(self.bridge.underruns, 0)


if __name__ == "__main__":
    unittest.main()

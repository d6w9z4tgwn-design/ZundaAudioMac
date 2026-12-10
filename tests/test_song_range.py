from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from zundaaudiomac.pitch import apply_song_shifts
from zundaaudiomac.song_range import SongRanges, best_shift, note_number, track_id
from zundaaudiomac.spotify import Song, SpotifyTimeline, playback_state


FIRST = "0123456789abcdefghABCD"
SECOND = "0123456789abcdefghEFGH"


class SongRangeTest(unittest.TestCase):
    def test_track_urls_and_note_names(self):
        self.assertEqual(track_id(f"https://open.spotify.com/intl-ja/track/{FIRST}?si=test"), FIRST)
        self.assertEqual(track_id(f"spotify:track:{FIRST}"), FIRST)
        with self.assertRaises(ValueError):
            track_id(f"https://other.example/track/{FIRST}")
        self.assertEqual([note_number(x) for x in ("G3", "A3", "C5", "D5", "B♭3")],
                         [55, 57, 72, 74, 58])

    def test_range_and_histogram_use_distinct_costs(self):
        self.assertEqual(best_shift(dict.fromkeys(range(55, 73), 1)), 2)
        self.assertEqual(best_shift({72: 20, 53: 1}), 2)
        self.assertEqual(best_shift({58: 1, 71: 1}), 0)
        self.assertEqual(best_shift({76: 30, 82: 10, 54: 1}), -8)

    def test_registry_replaces_existing_profile_and_keeps_zero_distinct(self):
        with TemporaryDirectory() as directory:
            registry = SongRanges(Path(directory))
            self.assertIsNone(registry.read_shift(FIRST))
            self.assertEqual(registry.register(FIRST, {55: 10, 72: 10}), 2)
            self.assertEqual(registry.read_shift(FIRST), 2)
            self.assertEqual(registry.register(FIRST, {59: 10}), 0)
            self.assertEqual(registry.read_shift(FIRST), 0)
            self.assertIsNone(registry.read_shift(SECOND))

    def test_audio_captured_before_a_switch_uses_the_same_locked_decision(self):
        registry = Mock()
        registry.read_shift.side_effect = [2, -3]
        t = SpotifyTimeline(registry, Mock())
        t.observe(100, (FIRST, 7))
        t.observe(105, (FIRST, 12))
        t.observe(108, None)
        t.observe(110, (FIRST, 15))
        t.observe(112, (FIRST, 17))
        t.observe(113, (SECOND, .5))
        self.assertEqual(t.window(110, 5 * 48000, 48000),
                         [(0, Song(FIRST, 2)), (120000, Song(SECOND, -3))])
        self.assertEqual(t.window(94, 6 * 48000, 48000), [(0, Song(FIRST, 2))])
        self.assertEqual(t.window(108.2, 48000, 48000), [(0, Song())])
        self.assertEqual(registry.read_shift.call_count, 2)

    def test_registered_shift_overrides_each_note_and_restores_manual_pitch_base(self):
        hz = np.full(100, 440., np.float32)
        hz[45] = 0  # A quiet or unvoiced frame still shares the song shift.
        local = np.full(100, 12, np.int8)
        out, content = apply_song_shifts(
            hz, local, [(0, None), (4800, 2), (28800, 0)], 48000, 10, 12,
        )
        np.testing.assert_array_equal(out[:20], 12)
        np.testing.assert_array_equal(out[20:70], 2)
        np.testing.assert_array_equal(out[70:], 0)
        np.testing.assert_array_equal(content[20:], 0)
        np.testing.assert_array_equal(hz[:20], 440)
        self.assertEqual(hz[45], 0)
        self.assertEqual(hz[46], 220)

    @patch("zundaaudiomac.spotify.subprocess.run")
    def test_player_metadata(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, f"spotify:track:{FIRST}\t8,41\n", "")
        self.assertEqual(playback_state(), (FIRST, 8.41))
        run.return_value = subprocess.CompletedProcess([], 0, "\n", "")
        self.assertIsNone(playback_state())
        run.return_value = subprocess.CompletedProcess([], 1, "", "permission denied")
        with self.assertRaisesRegex(RuntimeError, "permission denied"):
            playback_state()


if __name__ == "__main__":
    unittest.main()

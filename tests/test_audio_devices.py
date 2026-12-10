import unittest

from zundaaudiomac.gui import device_selection
from zundaaudiomac.realtime import resolve_device


def device(name, inputs=0, outputs=0):
    return {"name": name, "max_input_channels": inputs, "max_output_channels": outputs}


class AudioDeviceTest(unittest.TestCase):
    def setUp(self):
        self.blackhole = device("BlackHole 16ch", inputs=16, outputs=16)
        self.speakers = device("MacBook Airのスピーカー", outputs=2)
        self.headphones = device("WH-1000XM4", outputs=2)
        self.listing = [(0, self.blackhole), (2, self.speakers)]

    def test_gui_selection_follows_a_name_when_the_id_is_reused(self):
        self.assertEqual(resolve_device("2 · BlackHole 16ch", True, listing=self.listing),
                         (0, self.blackhole))
        self.assertEqual(device_selection(self.listing, [1, 0], "2 · BlackHole 16ch", "", True),
                         (["0 · BlackHole 16ch"], "0 · BlackHole 16ch"))

    def test_disconnected_headphones_do_not_fall_back_to_speakers(self):
        old = "2 · WH-1000XM4"
        self.assertEqual(device_selection(self.listing, [1, 0], old, "", False),
                         (["2 · MacBook Airのスピーカー"], old))
        with self.assertRaisesRegex(ValueError, "再生先"):
            resolve_device(old, False, listing=self.listing)
        reconnected = self.listing + [(4, self.headphones)]
        self.assertEqual(device_selection(reconnected, [1, 0], old, "", False)[1], "4 · WH-1000XM4")

    def test_similarly_named_devices_do_not_take_over_an_exact_selection(self):
        listing = [(4, device("WH-1000XM4 Hands-Free", outputs=2))]
        with self.assertRaises(ValueError):
            resolve_device("2 · WH-1000XM4", False, listing=listing)

    def test_stale_id_does_not_guess_between_duplicate_names(self):
        listing = [(4, self.headphones), (5, self.headphones)]
        with self.assertRaises(ValueError):
            resolve_device("2 · WH-1000XM4", False, listing=listing)
        self.assertEqual(resolve_device("5 · WH-1000XM4", False, listing=listing)[0], 5)

    def test_legacy_cli_numeric_and_name_arguments(self):
        self.assertEqual(resolve_device("0", True, listing=self.listing)[0], 0)
        self.assertEqual(resolve_device("BlackHole", True, listing=self.listing)[0], 0)
        self.assertEqual(device_selection(self.listing, [1, 0], "", "", False)[1],
                         "2 · MacBook Airのスピーカー")


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from zundaaudiomac.hsvc_engine import inspect_hsvc
from zundaaudiomac.voice_models import registered, resolve


class HSVCRegistrationTest(unittest.TestCase):
    def test_only_expected_hsvc_input_is_accepted(self):
        checkpoint = {
            "config": {"sample_rate": 48000, "hop_in": 480, "content_dim": 768},
            "weight": {},
            "embedder_model": "contentvec",
            "f0": 1,
        }
        self.assertEqual(inspect_hsvc(checkpoint)["architecture"], "hsvc")
        checkpoint["config"]["sample_rate"] = 32000
        with self.assertRaisesRegex(ValueError, "48 kHz"):
            inspect_hsvc(checkpoint)

    def test_pth_and_legacy_mlx_models_share_the_registry(self):
        with TemporaryDirectory() as directory:
            config = SimpleNamespace(directory=Path(directory))
            for key, architecture, rate, name in (("a" * 64, "hsvc", 48000, "new"),
                                                  ("b" * 64, "rvc", 40000, "old")):
                folder = config.directory / "voices" / key
                folder.mkdir(parents=True)
                record = {"name": name, "rate": rate, "version": "v2", "dimension": 768,
                          "f0": True, "band": None}
                if architecture == "hsvc":
                    record["architecture"] = architecture
                (folder / "registration.json").write_text(json.dumps(record))
            self.assertEqual([voice.name for voice in registered(config)], ["ずんだもん", "new", "old"])
            self.assertEqual(resolve(config, "a" * 64).weights.name, "source.pth")
            self.assertEqual(resolve(config, "b" * 64).weights.name, "voice.npz")


if __name__ == "__main__":
    unittest.main()

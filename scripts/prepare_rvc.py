"""Convert locally available Applio weights using the pinned RVC-MLX checkout."""

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types

import torch

from transformers import HubertModel

ROOT = Path(__file__).resolve().parents[1]
HUBERT = Path("rvc/models/embedders/contentvec/hubert_mlx.npz")
RMVPE = Path("rvc_mlx/models/predictors/rmvpe_mlx.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("applio", type=Path)
    parser.add_argument("--voice", type=Path, help="RVC v2 .pth, with a same-name .index")
    args = parser.parse_args()
    applio = args.applio.expanduser().resolve()
    voice = args.voice.expanduser().resolve() if args.voice else applio / "logs/zundamon-1/zundamon-1.pth"
    contentvec = applio / "rvc/models/embedders/contentvec"
    rmvpe = applio / "rvc/models/predictors/rmvpe.pt"
    index = voice.with_suffix(".index")
    for path in (contentvec / "pytorch_model.bin", contentvec / "config.json", rmvpe, voice, index):
        if not path.is_file():
            parser.error(f"Missing local model: {path}")

    checkpoint = torch.load(voice, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != "v2" or checkpoint.get("f0") != 1:
        parser.error("F0付きのRVC v2チェックポイントを指定してください")
    del checkpoint

    vendor = ROOT / "vendor/rvc-mlx"
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    sys.path.insert(0, str(vendor))
    # The converter only needs the loader; use its explicit local-only equivalent.
    utils = types.ModuleType("rvc.lib.utils")
    utils.load_embedding = lambda _: HubertModel.from_pretrained(contentvec, local_files_only=True)
    sys.modules["rvc.lib.utils"] = utils
    from tools import convert_hubert, convert_rmvpe, convert_rvc_model

    with tempfile.TemporaryDirectory(prefix=".rvc-prep-", dir=ROOT) as path:
        temp = Path(path)
        rmvpe_input = temp / "rvc/models/predictors/rmvpe.pt"
        for config in (temp / HUBERT, temp / RMVPE, rmvpe_input):
            config.parent.mkdir(parents=True, exist_ok=True)
        rmvpe_input.symlink_to(rmvpe)
        previous = Path.cwd()
        try:
            os.chdir(temp)
            convert_hubert.convert()
            convert_rmvpe.convert()
            convert_rvc_model.convert_weights(str(voice), str(temp / "zundamon.npz"))
        finally:
            os.chdir(previous)
        shutil.copyfile(index, temp / "zundamon.index")
        artifacts = {
            temp / HUBERT: vendor / HUBERT,
            temp / RMVPE: vendor / RMVPE,
            **{temp / f"zundamon.{ext}": models / f"zundamon.{ext}" for ext in ("npz", "json", "index")},
        }
        for path in artifacts:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Conversion did not produce {path}")
        for source, destination in artifacts.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)


if __name__ == "__main__":
    main()

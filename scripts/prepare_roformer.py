"""Prepare one RoFormer model before the realtime process is started."""

import argparse
from pathlib import Path
import shutil

from mlx_audio_separator import Separator

from zundaaudiomac.config import load
from zundaaudiomac.models import Roformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=Path, help="optional existing directory with checkpoint and YAML")
    args = parser.parse_args()
    _, config = load(args.config)
    config.directory.mkdir(parents=True, exist_ok=True)
    for model, yaml in config.stages():
        if not model:
            continue
        converted = config.directory / model
        if converted.is_file() and (config.directory / yaml).is_file():
            continue
        checkpoint = converted.with_suffix(".ckpt").name
        for name in (checkpoint, yaml):
            if args.seed and (args.seed / name).is_file() and not (config.directory / name).exists():
                shutil.copyfile(args.seed / name, config.directory / name)
        if not (config.directory / yaml).is_file() or not (config.directory / checkpoint).is_file():
            catalog = Separator(model_file_dir=str(config.directory), info_only=True)
            catalog.download_model_files(checkpoint)
        Roformer(config, checkpoint, yaml)
        if not converted.is_file():
            raise RuntimeError(f"変換後の重みがありません: {converted}")


if __name__ == "__main__":
    main()

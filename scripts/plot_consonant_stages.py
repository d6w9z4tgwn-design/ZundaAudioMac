"""Plot labelled singing stage spectra produced by validate_consonants.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--before", type=Path, required=True)
    cli.add_argument("--after", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cases = json.loads(args.fixture.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ("source", "separated", "dry", "conditioning", "generator", "rvc", "post_match", "vocal_final")
    for case in cases:
        name = case["name"]
        before = np.load(args.before / f"{name}-spectra.npz")
        after = np.load(args.after / f"{name}-spectra.npz")
        for i, (a, b, phone) in enumerate(case["labels"]):
            if phone not in {"sa", "shi", "su", "se", "so"}:
                continue
            start, end = max(0, round((a - .16) * 200)), round((b + .16) * 200)
            fig, axes = plt.subplots(len(stages), 2, figsize=(10, 10), sharex=True, sharey=True,
                                     layout="constrained")
            for row, stage in enumerate(stages):
                for col, source in enumerate((before, after)):
                    ax = axes[row, col]
                    key = "rvc" if stage == "generator" and stage not in source else stage
                    values = source[key][start:end].T
                    times = np.arange(start, start + values.shape[1]) / 200
                    shape = (times[0], times[-1], 0, source["freq_hz"][-1] / 1000)
                    im = ax.imshow(10 * np.log10(np.maximum(values, 1e-12)), origin="lower",
                                   aspect="auto", extent=shape, cmap="magma", vmin=-110, vmax=-40)
                    ax.axvline(a, color="white", alpha=.65, linewidth=.8)
                    ax.axvline(b, color="white", alpha=.65, linewidth=.8)
                    ax.set_ylim(0, 12)
                    if col == 0:
                        ax.set_ylabel(f"{stage}\nkHz")
            axes[0, 0].set_title("Before")
            axes[0, 1].set_title("After")
            axes[-1, 0].set_xlabel("Time (s)")
            axes[-1, 1].set_xlabel("Time (s)")
            fig.colorbar(im, ax=axes, label="Power per bin (dB)")
            fig.suptitle(f"{name}  /{phone}/")
            fig.savefig(args.output / f"{name}-{i:02}-{phone}.png", dpi=125)
            plt.close(fig)


if __name__ == "__main__":
    main()

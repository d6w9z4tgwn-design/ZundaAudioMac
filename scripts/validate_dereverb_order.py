"""Compare lead/back separation before and after vocal dereverberation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal
import soundfile as sf

from zundaaudiomac.audio import fit, resample, rms
from zundaaudiomac.config import load
from zundaaudiomac.models import Roformer
from zundaaudiomac.pipeline import stem

RATE = 44100
WINDOW = 12 * RATE


def read(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    data = resample(data, rate, RATE)
    return np.repeat(data, 2, axis=1) if data.shape[1] == 1 else data


def wet_voice(source, amount, seed):
    rng = np.random.default_rng(seed)
    duration = round(.46 * RATE)
    onset = round(.028 * RATE)
    t = np.arange(duration) / RATE
    ir = rng.normal(size=(duration, 2)) * np.exp(-np.log(1000) * t[:, None] / .37)
    ir[:onset] = 0
    ir[onset] += [7.0, 5.5]
    ir[round(.067 * RATE)] += [3.2, -3.7]
    tail = signal.oaconvolve(source, ir.astype(np.float32), axes=0)[:len(source)]
    return source + tail * (amount * rms(source) / max(rms(tail), 1e-9))


def metrics(estimate, wanted, other):
    y = estimate.flatten().astype(np.float64)
    ref, interference = (x.flatten().astype(np.float64) for x in (wanted, other))
    means = np.array([ref.mean(), interference.mean()])
    X = np.column_stack((ref - means[0], interference - means[1]))
    y -= y.mean()
    projection = X[:, 0] * (np.dot(X[:, 0], y) / max(np.dot(X[:, 0], X[:, 0]), 1e-12))
    coeff, *_ = np.linalg.lstsq(X, y, rcond=None)
    projected = X * coeff
    return {
        "si_sdr_db": float(20 * np.log10(max(rms(projection), 1e-10) / max(rms(y - projection), 1e-10))),
        "other_to_target_db": float(20 * np.log10(max(rms(projected[:, 1]), 1e-10) /
                                                   max(rms(projected[:, 0]), 1e-10))),
        "target_projection_db": float(20 * np.log10(max(abs(coeff[0]), 1e-10))),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--case", nargs=3, action="append", required=True, metavar=("NAME", "LEAD", "BACK"))
    cli.add_argument("--backing", type=Path, required=True)
    cli.add_argument("--condition", choices=("original-vocals", "added-room", "short-echo"))
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, config = load(Path(__file__).resolve().parents[1] / "config/quality.toml")
    separation, karaoke, dereverb = [
        Roformer(config, checkpoint, yaml) for checkpoint, yaml in config.stages()[:3]
    ]
    accompaniment = read(args.backing)
    results = []

    def split(vocals):
        stems = karaoke.split(vocals, RATE)
        return stem(stems, "vocals", "lead vocals"), stem(stems, "instrumental", "backing vocals")

    def remove(vocal):
        return stem(dereverb.split(vocal, RATE), "dry", "no reverb", "no echo", "vocals")

    for case, lead_path, back_path in args.case:
        lead, back = (read(path) for path in (lead_path, back_path))
        length = min(len(lead), len(back), WINDOW)
        # Fit every branch to the live window, then score only recorded samples.
        lead, back = (fit(x[:length], WINDOW) for x in (lead, back))
        adjust = .17 / max(rms(lead + back), 1e-9)
        lead, back = lead * adjust, back * adjust
        backing = fit(accompaniment[:length], WINDOW)
        backing = backing * (.75 * rms(lead + back) / max(rms(backing), 1e-9))
        echo = np.zeros_like(lead)
        delay = round(.038 * RATE)
        echo[delay:] = (lead[:-delay] + back[:-delay]) * np.array([.10, .18], dtype=np.float32)
        examples = (
            ("original-vocals", lead + back + backing),
            ("added-room", wet_voice(lead, .34, 77) + wet_voice(back, .47, 125) + backing),
            ("short-echo", lead + back + echo + backing),
        )
        # Use one gain for both mixes and stems. Keep the test inputs within
        # the playback range without clipping a transient or changing ratios.
        peak = max(float(np.max(np.abs(mix))) for _, mix in examples)
        gain = min(1., .94 / max(peak, 1e-9))
        lead, back = lead * gain, back * gain
        case_dir = args.output / case
        case_dir.mkdir(exist_ok=True)
        for name, track in (("lead", lead), ("back", back)):
            sf.write(case_dir / f"reference-{name}.wav", track[:length], RATE, "FLOAT")
        for name, example in examples:
            if args.condition and args.condition != name:
                continue
            mix = example * gain
            start = perf_counter()
            estimated = stem(separation.split(mix, RATE), "vocals")
            separation_s = perf_counter() - start
            row = {"case": case, "condition": name, "seconds": length / RATE,
                   "vocal_separation_s": separation_s}
            orders = (("current", "dereverb_first") if name == "original-vocals"
                      else ("dereverb_first", "current"))
            for order in orders:
                start = perf_counter()
                output = tuple(map(remove, split(estimated))) if order == "current" else split(remove(estimated))
                duration = perf_counter() - start
                scores = [metrics(out[:length], ref[:length], wrong[:length])
                          for out, ref, wrong in zip(output, (lead, back), (back, lead))]
                for kind, track in zip(("lead", "back"), output):
                    sf.write(case_dir / f"{name}-{order}-{kind}.wav", track[:length], RATE, "FLOAT")
                row[order] = {"lead": scores[0], "back": scores[1],
                              "karaoke_dereverb_s": duration, "dereverb_calls": 2 if order == "current" else 1}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            (args.output / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

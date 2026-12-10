"""Compare the backed-up and current acoustic matching on identical stems."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TQDM_DISABLE"):
    os.environ.setdefault(variable, "1")

import numpy as np
from scipy import signal
import soundfile as sf

from zundaaudiomac.audio import fit, limit, resample, rms
from zundaaudiomac.config import load
from zundaaudiomac.matching import VocalMatcher, loudness
from zundaaudiomac.models import Roformer, Voice
from zundaaudiomac.pipeline import stem
from zundaaudiomac.room import decay_time, estimate_room

ROOT = Path(__file__).resolve().parents[1]
RATE = 48000


def old_space(path):
    spec = importlib.util.spec_from_file_location("previous_audio", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render_space


def power_levels(wave):
    n = RATE // 10
    blocks = fit(wave, ((len(wave) + n - 1) // n) * n).reshape(-1, n, wave.shape[1])
    return 10 * np.log10(np.maximum(np.mean(blocks ** 2, axis=(1, 2)), 1e-12))


def pan(stereo):
    left, right = (rms(stereo[:, i]) for i in range(2))
    return 20 * np.log10(max(right, 1e-9) / max(left, 1e-9))


def band_balance(stereo):
    n = 4096
    freq, power = signal.welch(stereo, RATE, nperseg=n, axis=0)
    energy = np.array([np.sum(power[(freq >= lo) & (freq < hi)])
                       for lo, hi in ((90, 250), (250, 500), (500, 1000),
                                      (1000, 2000), (2000, 4000), (4000, 8000))])
    return 10 * np.log10(np.maximum(energy / max(energy.sum(), 1e-12), 1e-12))


def metrics(vocal, ref, accompaniment):
    r, y = power_levels(ref), power_levels(vocal)
    active = r > max(-58, np.max(r) - 28)
    mix = limit(accompaniment + vocal, RATE)
    return {
        "reference_ratio_lu": loudness(ref, RATE) - loudness(accompaniment, RATE),
        "output_ratio_lu": loudness(vocal, RATE) - loudness(accompaniment, RATE),
        "envelope_mae_db": np.mean(np.abs(r[active] - y[active])),
        "band_mae_db": np.mean(np.abs(band_balance(vocal) - band_balance(ref))),
        "pan_error_db": abs(pan(vocal) - pan(ref)),
        "dropout_percent": float(100 * np.mean(y[active] < r[active] - 18)),
        "clipping_percent": float(100 * np.mean(np.abs(mix) >= 1)),
        "sample_peak": np.max(np.abs(mix)),
    }


def normalize_shape(wave, length):
    return fit(wave, length).astype(np.float32)


def _ir_metrics(ir, expected, description):
    length = len(expected)
    ir = normalize_shape(ir, length)
    cosine = np.sum(ir * expected) / max(np.linalg.norm(ir) * np.linalg.norm(expected), 1e-9)
    return {"ir_cosine": float(cosine),
            "predelay_ms": description.get("predelay_ms"),
            "rt60_s": description.get("rt60_estimate_s")}


def synthetic(old, destination):
    rng = np.random.default_rng(670)
    n = 12 * RATE
    t = np.arange(n) / RATE
    phase = 2 * np.pi * np.cumsum(143 + 10 * np.sin(2 * np.pi * 3.4 * t)) / RATE
    phonemes = sum(np.sin(phase * i) / (1 + i * .25) for i in range(1, 19))
    envelope = np.clip(np.sin(t * np.pi / 1.47), 0, 1) ** .85
    # Broadband excitation supports ground-truth system identification.
    mono = (.045 * phonemes + .12 * rng.standard_normal(n) + .025 * np.sin(phase)) * envelope
    mono = mono.astype(np.float32)
    dry = mono[:, None] * np.array([1, .64], dtype=np.float32)
    ir_time = np.arange(RATE) / RATE
    delay, rt60 = .026, .72
    ir = np.column_stack((rng.standard_normal(RATE), rng.standard_normal(RATE))).astype(np.float32)
    ir *= (.0045 * np.exp(-np.log(1000) * np.maximum(0, ir_time - delay) / rt60))[:, None]
    ir[ir_time < delay] = 0
    for at, weights in ((.026, [.19, .12]), (.047, [.09, -.06]), (.073, [.05, .07]), (.188, [.024, .03])):
        ir[round(at * RATE)] += weights
    wet = signal.oaconvolve(dry.mean(axis=1)[:, None], ir, axes=0)[:n].astype(np.float32)
    original = dry + wet
    bright = signal.sosfilt(signal.butter(2, 1600, "highpass", fs=RATE, output="sos"), mono)
    replacement = (mono * .48 + bright * .93) * (1.05 + .32 * np.cos(t * 2))
    replacement = replacement.astype(np.float32)
    accomp = signal.sosfilt(signal.butter(3, 1800, fs=RATE, output="sos"), rng.standard_normal((n, 2)), axis=0)
    accomp = (accomp * .054).astype(np.float32)
    begin = time.perf_counter()
    baseline, previous_room = old(replacement, dry, wet, RATE)
    old_time = time.perf_counter() - begin
    begin = time.perf_counter()
    current, room = VocalMatcher(RATE, 10 * RATE, 2 * RATE).render(
        replacement, dry, original, wet, loudness(accomp, RATE))
    new_time = time.perf_counter() - begin
    candidate, _, description = estimate_room(dry, original, wet, RATE)
    assert candidate is not None
    impulse = np.zeros(n, dtype=np.float32)
    impulse[0] = 1
    old_ir, _ = old(impulse, dry, wet, RATE)
    old_ir[:round(.010 * RATE)] = 0
    # Identification runs at 24 kHz. Compare the same bandwidth for both IRs.
    def bandwidth(x):
        return resample(x, RATE, 24000)
    result = {
        "known_room": {"predelay_ms": delay * 1000, "rt60_s": decay_time(np.sum(ir**2, axis=1), RATE),
                       "tail_design_rt60_s": rt60},
        "old_ir": _ir_metrics(bandwidth(old_ir[:RATE]), bandwidth(ir), previous_room),
        "new_ir": _ir_metrics(bandwidth(candidate), bandwidth(ir), description),
        "old": metrics(baseline, original, accomp), "new": metrics(current, original, accomp),
        "old_dsp_s": old_time, "new_dsp_s": new_time, "new_room": room,
    }
    for key, voice in (("synthetic-before", baseline), ("synthetic-after", current)):
        sf.write(destination / f"{key}.wav", limit(accomp + voice, RATE), RATE)
    return result


def measure_song(vocal_path, back_path, voice, dereverb, old, destination, name):
    def read(path):
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        return resample(x, rate, RATE)
    vocal, accomp = read(vocal_path), read(back_path)
    n = min(len(vocal), len(accomp))
    vocal, accomp = vocal[:n], accomp[:n]
    padded = fit(vocal, 12 * RATE)
    dry = stem(dereverb.split(padded, RATE), "dry")[:n]
    wet = vocal - dry
    # Match the random excitation for the two RVC paths.
    import mlx.core as mx
    lead = dry.mean(axis=1)
    mx.random.seed(860)
    legacy = voice.convert(lead, RATE)
    mx.random.seed(860)
    raw, voiced = voice.convert(lead, RATE, match_envelope=False, return_voicing=True)
    before, _ = old(legacy, dry, wet, RATE)
    after, room = VocalMatcher(RATE, 10 * RATE, 2 * RATE).render(
        raw, dry, vocal, wet, loudness(accomp, RATE), voiced=voiced,
    )
    for key, wave in (("before", before), ("after", after), ("reference", vocal)):
        sf.write(destination / f"{name}-{key}.wav", limit(accomp + wave, RATE), RATE)
    return {"before": metrics(before, vocal, accomp), "after": metrics(after, vocal, accomp), "room": room}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--song", nargs=3, action="append", metavar=("NAME", "VOCALS", "BACKING"), default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    old = old_space(args.baseline_audio)
    result = {"synthetic": synthetic(old, args.output)}
    print("synthetic", json.dumps(result["synthetic"], default=float), flush=True)
    identified = result["synthetic"]["new_ir"]
    known = result["synthetic"]["known_room"]
    assert identified["ir_cosine"] > .95
    assert abs(identified["rt60_s"] - known["rt60_s"]) < .15
    assert abs(identified["predelay_ms"] - known["predelay_ms"]) < 2
    new, prior = [result["synthetic"][key] for key in ("new", "old")]
    gain_error = lambda item: abs(item["output_ratio_lu"] - item["reference_ratio_lu"])
    assert gain_error(new) < gain_error(prior)
    assert new["pan_error_db"] < prior["pan_error_db"]
    assert new["clipping_percent"] == 0
    if args.song:
        _, model = load(ROOT / "config/quality.toml")
        voice = Voice(model)
        dereverb = Roformer(model, model.dereverb, model.dereverb_config)
        for name, vocals, backing in args.song:
            result[name] = measure_song(vocals, backing, voice, dereverb, old, args.output, name)
            print(name, json.dumps(result[name], default=float), flush=True)
            assert gain_error(result[name]["after"]) <= gain_error(result[name]["before"]) + .1
            assert result[name]["after"]["clipping_percent"] == 0
    (args.output / "metrics.json").write_text(json.dumps(result, default=float, indent=2) + "\n")


if __name__ == "__main__":
    main()

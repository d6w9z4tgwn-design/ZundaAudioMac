"""Run a reproducible before/after experiment using the active Python source tree."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TQDM_DISABLE"):
    os.environ.setdefault(variable, "1")

import librosa
import mlx.core as mx
import numpy as np
from scipy import signal
import soundfile as sf

from zundaaudiomac.audio import fit, resample, rms
from zundaaudiomac.config import load
from zundaaudiomac.models import Voice

NOTES = np.array([43, 55, 65, 82, 110, 147, 220, 330, 440, 550, 660, 880, 1100, 1320, 1600])
SR = 16000
# Use the same periodicity evaluator for both source versions. YIN is separate
# from the converter's RMVPE detector.
spec = importlib.util.spec_from_file_location("range_evaluator", ROOT / "src/zundaaudiomac/pitch.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def sweep():
    t = np.arange(12800) / SR
    vibrato = 2 ** (0.20 * np.sin(2 * np.pi * 5 * t) / 12)
    envelope = np.minimum(1, t / 0.08) * np.clip((0.74 - t) / 0.08, 0, 1)
    segments = []
    for note in NOTES:
        phase = np.cumsum(note * vibrato) * 2 * np.pi / SR
        wave = np.zeros_like(t)
        for partial in range(1, min(45, 7200 // note) + 1):
            formant = sum(np.exp(-0.5 * ((note * partial - formant) / width) ** 2)
                          for formant, width in ((720, 140), (1240, 170), (2550, 230)))
            wave += np.sin(phase * partial) * (0.25 + formant) / partial ** 0.8
        wave *= 0.095 / rms(wave[2400:8800])
        segments.append(wave * envelope)
    full = np.concatenate(segments).astype(np.float32)
    f0 = np.concatenate([note * vibrato[::160] for note in NOTES])
    active = np.tile((t[::160] >= 0.18) & (t[::160] < 0.59), len(NOTES))
    return full, f0, active


def db(value):
    return np.round(20 * np.log10(np.maximum(value, 1e-9)), 2)


def pitch_stats(reference, estimated, active):
    valid = active & (estimated > 0)
    cents = np.zeros_like(reference)
    cents[valid] = np.abs(1200 * np.log2(estimated[valid] / reference[valid]))
    within = valid & (cents <= 50)
    octave = valid & (np.abs(cents - 1200) <= 75)
    return {
        "voiced_percent": float(np.round(100 * np.mean(valid[active]), 2)),
        "within_50_cents_percent": float(np.round(100 * np.mean(within[active]), 2)),
        "median_cents": float(np.round(np.median(cents[valid]), 2)) if np.any(valid) else None,
        "octave_error_percent": float(np.round(100 * np.mean(octave[active]), 2)),
    }


def evaluate(voice, x, ref, active, output, tag):
    filtered = signal.sosfiltfilt(voice.highpass, x).astype(np.float32)
    npad = 1600
    _, detected = voice.pitch_contour(np.pad(filtered, npad, mode="reflect"))
    detected = detected[10:10 + len(ref)]
    mx.random.seed(420)
    start = time.perf_counter()
    y = voice.convert(x, SR)
    elapsed = time.perf_counter() - start
    assert y.shape == x.shape and np.isfinite(y).all()
    sf.write(output / f"{tag}-converted.wav", y, SR, subtype="FLOAT")
    f0 = librosa.yin(y, fmin=34, fmax=1950, sr=SR, frame_length=1536, hop_length=160)[:len(ref)]
    periodicity, _ = evaluator._periodicity(y, np.arange(len(f0)), f0)
    f0[periodicity < 0.67] = 0
    source_rms, output_rms = [librosa.feature.rms(y=data, frame_length=480, hop_length=160)[0][:len(ref)]
                              for data in (x, y)]
    dropped = output_rms < source_rms * 10 ** (-18 / 20)
    expected_pairs = active[1:] & active[:-1]
    retained_pairs = expected_pairs & ~dropped[1:] & ~dropped[:-1] & (f0[1:] > 0) & (f0[:-1] > 0)
    def metrics(mask):
        return {
            "detector": pitch_stats(ref, detected, mask),
            "converted": pitch_stats(ref, f0, mask),
            "dropout_percent": float(np.round(100 * np.mean(dropped[mask]), 2)),
            "source_rms_dbfs": float(db(rms(source_rms[mask]))),
            "converted_rms_dbfs": float(db(rms(output_rms[mask]))),
        }

    result = metrics(active)
    result.update(continuity_percent=float(np.round(100 * np.mean(retained_pairs[expected_pairs]), 2)),
                  peak=float(np.round(np.max(np.abs(y)), 5)),
                  seconds=round(elapsed, 3), rtf=round(elapsed / (len(x) / SR), 3))
    if tag == "sweep":
        result["by_note"] = {
            str(note): metrics(active & (np.arange(len(ref)) // 80 == i))
            for i, note in enumerate(NOTES)
        }
    (output / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    row = {key: value for key, value in result.items() if key != "by_note"}
    print(tag, json.dumps(row), flush=True)
    return result


def measure_stages(voice, cases, accompaniment, output, audio, model):
    """Measure the optional separation path on aligned vocal/backing stems."""
    from zundaaudiomac.audio import limit
    from zundaaudiomac.duet import Duet
    from zundaaudiomac.models import Roformer
    from zundaaudiomac.pipeline import stem

    _, quality = load(ROOT / "config/quality.toml")
    _, duet = load(ROOT / "config/duet.toml")
    rate = audio.sample_rate
    backing, backing_rate = sf.read(accompaniment, dtype="float32", always_2d=True)
    backing = fit(resample(backing, backing_rate, rate), audio.window)
    separator = Roformer(model, model.separator, model.separator_config)
    karaoke = Roformer(quality, quality.karaoke, quality.karaoke_config)
    dereverb = Roformer(quality, quality.dereverb, quality.dereverb_config)

    def levels(wave, length):
        clip = wave[:length]
        mono = clip.mean(axis=1) if clip.ndim == 2 else clip
        hz = voice.pitch_contour(resample(mono, rate, SR))[1]
        return {
            "rms_dbfs": float(db(rms(clip))),
            "window_rms_dbfs": float(db(rms(wave))),
            "peak": round(float(np.max(np.abs(clip))), 5),
            "voiced_percent": round(float(100 * np.mean(hz > 0)), 2),
            "median_f0_hz": round(float(np.median(hz[hz > 0])), 2) if np.any(hz > 0) else None,
        }

    report = {}
    singer_model = Duet(duet.directory / duet.duet, audio)
    try:
        for name, samples in cases:
            samples = resample(samples, SR, rate)
            length = min(len(samples), audio.window)
            ref = fit(samples, audio.window)
            mix = limit(ref[:, None] + backing, rate)
            separated = separator.split(mix, rate)
            vocals = stem(separated, "vocals")
            tracks = karaoke.split(vocals, rate)
            lead, harmony = stem(tracks, "vocals"), stem(tracks, "instrumental")
            dry = stem(dereverb.split(vocals, rate), "dry")
            lead_mono = dry.mean(axis=1)
            converted = voice.convert(lead_mono, rate)
            item = dict(
                reference=levels(ref, length),
                separated=levels(vocals, length),
                lead=levels(lead, length),
                harmony=levels(harmony, length),
                duet=[levels(part, length) for part in singer_model.split(vocals)],
                dry=levels(dry, length),
                converted=levels(converted, length),
            )
            final_mix = stem(separated, "instrumental") + converted[:, None]
            item["pre_limiter"] = levels(final_mix, length)
            item["post_limiter"] = levels(limit(final_mix, rate), length)
            report[name] = item
    finally:
        singer_model.close()
    (output / "stages.json").write_text(json.dumps(report, indent=2) + "\n")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocals", type=Path, default=ROOT / "output/checks/reference-vocals.wav")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage-probe", type=Path, metavar="INSTRUMENTAL",
                        help="trace separation, duet, dereverb and limiter using an aligned backing stem")
    parser.add_argument("--assert-regression", action="store_true", help="check the corrected range on the synthetic input")
    parser.add_argument("--model", help="registered RVC model ID")
    parser.add_argument("--without-range-adaptation", action="store_true",
                        help="compare an external model without the calibrated range")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    audio, model = load(ROOT / "config/live.toml")
    if args.model:
        from zundaaudiomac.voice_models import resolve

        from dataclasses import replace

        selected = resolve(model, args.model)
        if args.without_range_adaptation:
            selected = replace(selected, band=None)
        voice = Voice(model, selected)
    else:
        voice = Voice(model)
    test, ref, voiced = sweep()
    # Initialize model kernels and the audio analysis cache before the timed runs.
    voice.convert(test[4 * SR:5 * SR], SR)
    report = evaluate(voice, test, ref, voiced, output, "sweep")
    if args.assert_regression:
        assert report["detector"]["within_50_cents_percent"] >= 90, report["detector"]
        assert report["converted"]["within_50_cents_percent"] >= 75, report["converted"]

    data, rate = sf.read(args.vocals, dtype="float32", always_2d=True)
    real = resample(data.mean(axis=1), rate, SR)
    original = output / "real-input.wav"
    sf.write(original, real, SR, subtype="FLOAT")
    ref = voice.engine.rmvpe_model.infer_from_audio(real)
    reference_frames = min(len(ref), len(real) // 160)
    ref = ref[:reference_frames]
    active = ref > 0
    active[:12] = active[-12:] = False

    cases = []
    for label, steps in (("original", 0), ("low", -24), ("high", 17)):
        x = real
        if steps:
            shifted = output / f"real-{label}-input.wav"
            subprocess.run(["rubberband", "-q", "-3", "-F", f"-p{steps}", str(original), str(shifted)], check=True)
            x, _ = sf.read(shifted, dtype="float32")
            x = fit(x, len(real))
        evaluate(voice, x, ref * 2 ** (steps / 12), active, output, f"real-{label}")
        cases.append((label, x))
    if args.stage_probe:
        measure_stages(voice, cases, args.stage_probe, output, audio, model)


if __name__ == "__main__":
    main()

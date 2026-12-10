"""Evaluate labelled Japanese singing across the conversion stages."""

import argparse
import json
import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TQDM_DISABLE"):
    os.environ.setdefault(key, "1")

import mlx.core as mx
import numpy as np
from scipy import fft, signal
import soundfile as sf

from zundaaudiomac.audio import fit, limit, resample
from zundaaudiomac.config import load
from zundaaudiomac.matching import VocalMatcher, loudness
from zundaaudiomac.models import Roformer, Voice
from zundaaudiomac.pipeline import stem

ROOT = Path(__file__).resolve().parents[1]
RATE = 48000
FRICATIONS = {"sa", "shi", "su", "se", "so"}
CONTROLS = {"k", "ky", "t", "ts", "ch", "h", "hy", "f"}
VOWELS = set("aiueo")
FFT_SIZE = 1024
HOP = 240


def read(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample(samples, rate, RATE)


def spectrum(x):
    x = np.pad(x, FFT_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, FFT_SIZE)[::HOP]
    window = signal.windows.hann(FFT_SIZE, sym=False).astype(np.float32)
    return np.abs(fft.rfft(frames * window, axis=1)) ** 2 / (FFT_SIZE * np.sum(window**2))


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def measure_frames(waves, labels, period, feature_movement, steps):
    frequencies = fft.rfftfreq(FFT_SIZE, 1 / RATE)
    bins = [(f >= low) & (f < high) for low, high in ((100, 2400), (2400, 4200), (4200, 8000), (8000, 11000))
            for f in [frequencies]]
    measure = {
        key: np.column_stack([power[:, pick].sum(axis=1) for pick in bins])
        for key, power in waves.items()
    }
    rows = []
    for a, b, phone in labels:
        if phone not in FRICATIONS | CONTROLS | VOWELS or b - a < .018:
            continue
        # The recorded alignments have 5 ms resolution. Trim at most 10 ms
        # to avoid counting the neighboring vowel as consonant energy.
        edge = min(.010, (b - a) * .15)
        start, stop = round((a + edge) * 200), round((b - edge) * 200)
        if not 0 <= start < stop <= len(measure["source"]):
            continue
        ix = slice(start, stop)
        control = slice(round((a + edge) * 100), round((b - edge) * 100))
        high = measure["source"][ix, 1:3].sum(axis=1)
        active = high >= max(np.max(high) * .14, 1e-10)
        length = float(np.count_nonzero(active) * 5)
        levels = {}
        for key, band in measure.items():
            levels[key] = {
                "bands_db": db(band[ix].mean(axis=0)).round(3).tolist(),
                "frication_db": round(float(db(band[ix, 1:3].sum(axis=1).mean())), 3),
                "retained_percent": round(float(100 * np.mean(
                    (band[ix, 1:3].sum(axis=1)[active] >= high[active] * 10**(-10 / 10)))), 2),
                "duration_ms": float(np.count_nonzero(
                    active & (band[ix, 1:3].sum(axis=1) >= high * 10**(-10 / 10))) * 5),
            }
        rows.append({
            "phone": phone, "from_s": a, "to_s": b, "reference_ms": length, "stages": levels,
            "voiced_percent": {key: round(float(100 * np.mean(data[control] > 0)), 2)
                               for key, data in period.items()},
            "faiss_feature_change": round(float(np.mean(feature_movement[control])), 4),
            "range_conditioned_percent": round(float(100 * np.mean(steps[control] != 0)), 2),
        })
    return rows


def capture_voice(voice, lead, *, advanced=False):
    """Inspect the exact feature vectors delivered to the model in one pass."""
    model = voice.engine.pipeline
    voice_conversion = model.voice_conversion
    embedder = model.hubert_model
    stages = {}

    def embedding(x):
        values = embedder(x)
        stages["raw"] = np.array(values)[0]
        return values

    def forward(m, network, sid, audio, coarse, hz, *args, **kwargs):
        def synthesize(features, lengths, pitch, pitch_hz, ids):
            original = np.repeat(stages["raw"], 2, axis=0)[:features.shape[1]]
            used = np.array(features)[0]
            ratio = np.linalg.norm(used - original, axis=1) / np.maximum(np.linalg.norm(original, axis=1), 1e-9)
            stages["feature_change"] = ratio[10:]
            stages["conditioning"] = resample(audio, 16000, RATE)[RATE // 10:RATE // 10 + len(lead)]
            stages["hz"] = np.asarray(hz[10:])
            return network.infer(features, lengths, pitch, pitch_hz, ids)
        return voice_conversion(m, SimpleNamespace(infer=synthesize), sid, audio, coarse, hz, *args, **kwargs)

    model.hubert_model = embedding
    model.voice_conversion = forward
    try:
        mx.random.seed(190)
        start = time.perf_counter()
        kwargs = {"match_envelope": False, "return_voicing": True}
        if advanced:
            kwargs["dry_frication_reference"] = True
        if advanced:
            from zundaaudiomac import models

            original_rebalance = models.rebalance
            def trace_rebalance(wave, *args, **kwargs):
                stages["generator"] = wave
                return original_rebalance(wave, *args, **kwargs)
            with patch.object(models, "rebalance", side_effect=trace_rebalance):
                result, _ = voice.convert(lead, RATE, **kwargs)
        else:
            result, _ = voice.convert(lead, RATE, **kwargs)
            stages["generator"] = result
        elapsed = time.perf_counter() - start
    finally:
        model.voice_conversion = voice_conversion
        model.hubert_model = embedder
    return result, stages, elapsed


def run_case(item, fixture_root, backing, separator, dereverb, voice, output, advanced):
    original = read(fixture_root / item["wav"]).mean(axis=1)
    offset = round(item["offset"] * RATE)
    n = RATE * 12
    source = fit(original[offset:offset + n], n)
    # The recordings are a cappella. Use identical accompaniment and a small
    # known echo to exercise both source separation and dereverb.
    vocal = .50 * source
    stereo = np.column_stack((vocal, vocal)).astype(np.float32)
    delay = round(.038 * RATE)
    stereo[delay:] += vocal[:-delay, None] * np.array([.10, .18], dtype=np.float32)
    instrumental = fit(backing * .65, n)
    stems = separator.split(stereo + instrumental, RATE)
    separated, music = stem(stems, "vocals"), stem(stems, "instrumental")
    dried = stem(dereverb.split(separated, RATE), "dry")
    lead = dried.mean(axis=1)
    mx.eval(voice.engine.hubert_model.parameters())
    from zundaaudiomac.pitch import range_plan
    hz = voice.pitch_contour(resample(lead, RATE, 16000))[1]
    rendered, trace, elapsed = capture_voice(voice, lead, advanced=advanced)
    mix_before = loudness(music, RATE)
    matcher = VocalMatcher(RATE, RATE * 10, RATE * 2)
    if advanced and "accompaniment" in inspect.signature(matcher.render).parameters:
        spatial, _ = matcher.render(rendered, dried, separated, separated - dried,
                                    mix_before, accompaniment=music, voiced=trace["hz"] > 0)
    else:
        spatial, _ = matcher.render(rendered, dried, separated, separated - dried, mix_before)
    if advanced:
        from zundaaudiomac.pipeline import VOCAL_PRESENCE_GAIN
        boosted = spatial * VOCAL_PRESENCE_GAIN
    else:
        boosted = spatial
    mixed = limit(music + boosted, RATE)
    waves = {"source": vocal, "separated": separated.mean(axis=1), "dry": lead,
             "conditioning": fit(trace["conditioning"], n), "generator": trace["generator"], "rvc": rendered,
             "post_match": spatial.mean(axis=1), "vocal_final": boosted.mean(axis=1), "mix": mixed.mean(axis=1)}
    spectra = {key: spectrum(value) for key, value in waves.items()}
    raw_hz = voice.pitch_contour(resample(rendered, RATE, 16000))[1]
    before_hz = voice.pitch_contour(resample(vocal, RATE, 16000))[1]
    measures = measure_frames(spectra, item["labels"], {"source": before_hz, "dry": hz, "conditioned": trace["hz"], "rvc": raw_hz},
                              trace["feature_change"], range_plan(hz))
    # Quantify pitch performance on genuine vowel frames.
    vowel = np.zeros(min(len(hz), len(raw_hz)), dtype=bool)
    for a, b, phone in item["labels"]:
        if phone in VOWELS:
            vowel[round((a + .025)*100):round((b - .025)*100)] = True
    vowel &= hz[:len(vowel)] > 0
    paired = vowel & (raw_hz[:len(vowel)] > 0)
    deviations = np.abs(1200 * np.log2(raw_hz[:len(vowel)][paired] / hz[:len(vowel)][paired]))
    for name in ("dry", "rvc", "vocal_final", "mix"):
        sf.write(output / f"{item['name']}-{name}.wav", waves[name] if name != "mix" else mixed, RATE)
    np.savez_compressed(output / f"{item['name']}-spectra.npz", freq_hz=fft.rfftfreq(FFT_SIZE, 1 / RATE), **spectra)
    return {"phones": measures, "voice_s": elapsed, "voice_rtf": elapsed / 12,
            "vowels_within_50c_percent": float(100 * np.count_nonzero(deviations <= 50) / max(1, np.count_nonzero(vowel))),
            "vowel_median_error_cents": float(np.median(deviations)) if len(deviations) else None,
            "backing_lkfs": mix_before, "matched_vocal_lkfs": loudness(spatial, RATE),
            "final_vocal_lkfs": loudness(boosted, RATE), "peak": float(np.max(np.abs(mixed))),
            "clipping_percent": float(100 * np.mean(np.abs(mixed) >= 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--before", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    items = json.loads(args.fixture.read_text())
    _, config = load(ROOT / "config/quality.toml")
    voice = Voice(config)
    sep = Roformer(config, config.separator, config.separator_config)
    dry = Roformer(config, config.dereverb, config.dereverb_config)
    backing = read(ROOT / "output/checks/reference-instrumental.wav")
    backing = np.tile(backing, (2, 1))
    results = {}
    for item in items:
        print(item["name"], flush=True)
        results[item["name"]] = run_case(item, args.fixture.parent, backing, sep, dry, voice, args.output, not args.before)
    if not args.before:
        for summary in results.values():
            from zundaaudiomac.pipeline import VOCAL_PRESENCE_GAIN
            assert abs(summary["final_vocal_lkfs"] - summary["matched_vocal_lkfs"]
                       - 20 * np.log10(VOCAL_PRESENCE_GAIN)) < .025
            assert summary["clipping_percent"] == 0
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

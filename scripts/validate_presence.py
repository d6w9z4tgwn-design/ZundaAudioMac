"""Measure stage-level +4 dB mixing, masking and late room widening."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from zundaaudiomac.audio import mix_with_headroom
from zundaaudiomac.matching import VocalMatcher, loudness
from zundaaudiomac.pipeline import VOCAL_PRESENCE_GAIN
from zundaaudiomac.room import decay_time, estimate_room


def late_width(ir, rate):
    late = ir[rate // 10:]
    side = np.mean((late[:, 0] - late[:, 1]) ** 2)
    mid = np.mean((late[:, 0] + late[:, 1]) ** 2)
    return float(10 * np.log10(max(side, 1e-12) / max(mid, 1e-12)))


def synthetic():
    rate = 48000
    rng = np.random.default_rng(115)
    t = np.arange(rate * 6) / rate
    time_ir = np.arange(rate) / rate
    excitation = rng.normal(size=len(t)) * .09
    excitation += .1 * np.sin(2 * np.pi * 1870 * t)
    envelope = (np.sin(2 * np.pi / 1.8 * t) ** 2) * .8 + .15
    converted = (excitation * envelope).astype(np.float32)
    dry = np.column_stack([converted, converted])
    rt60 = .72
    predelay = .025
    decay = np.exp(-np.log(1000) * np.maximum(time_ir - predelay, 0) / rt60) * (time_ir >= predelay)
    mid = .003 * decay * rng.normal(size=rate)
    side = .00065 * decay * rng.normal(size=rate)
    reference = np.column_stack([mid + side, mid - side]).astype(np.float32)
    reference[round(predelay * rate)] += [.16, .13]
    reference[round(.043 * rate)] += [.060, .043]
    wet = signal.oaconvolve(converted[:, None], reference, axes=0)[:len(dry)]
    wet = wet.astype(np.float32)
    original = dry + wet
    music = (.16 * np.sin(2 * np.pi * 1810 * t)).astype(np.float32)
    backing = np.column_stack([music, -music])
    raw, _, cues = estimate_room(dry, original, wet, rate)
    assert raw is not None
    matcher = VocalMatcher(rate, 4 * rate, 2 * rate)
    render, info = matcher.render(converted, dry, original, wet, loudness(backing, rate),
                                  accompaniment=backing, voiced=np.ones(len(t) // 480, bool))
    final, cut = mix_with_headroom(backing, render * VOCAL_PRESENCE_GAIN, rate)
    ratio = loudness(final - backing, rate) - loudness(backing, rate)
    gain = loudness(final - backing, rate) - loudness(render, rate)
    assert abs(gain - 4) < .025 and np.max(abs(final)) < .95
    assert info["masking_eq_db"][4] > 0
    assert late_width(matcher.ir, rate) > late_width(raw, rate)
    return {"predelay_ms": cues["predelay_ms"], "known_rt60_s": decay_time(np.sum(reference ** 2, axis=1), rate),
            "raw_rt60_s": decay_time(np.sum(raw ** 2, axis=1), rate),
            "output_rt60_s": decay_time(np.sum(matcher.ir ** 2, axis=1), rate),
            "late_side_before_db": late_width(raw, rate), "late_side_after_db": late_width(matcher.ir, rate),
            "wet_energy_change_db": float(10 * np.log10(np.sum(matcher.ir**2) / np.sum(raw**2))),
            "masking_eq_db": info["masking_eq_db"], "gain_lu": gain, "ratio_lu": ratio,
            "headroom_cut_db": cut, "peak": float(np.max(abs(final)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = synthetic()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

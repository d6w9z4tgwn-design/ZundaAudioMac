"""Compare output gaps under reproducible load, or run real inference with mock CoreAudio."""

import argparse
import inspect
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import soundfile as sf

from zundaaudiomac.audio import Crossfade, resample
from zundaaudiomac.config import load
from zundaaudiomac.pipeline import Pipeline
from zundaaudiomac.realtime import Bridge


TIMES = SimpleNamespace(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0)


def make_bridge(audio, models):
    if "reserve_seconds" not in inspect.signature(Bridge).parameters:
        return Bridge(audio)
    multi_stage = any((models.duet, models.karaoke, models.dereverb, models.ensemble, models.singer_splitter))
    return Bridge(audio, reserve_seconds=4.5 if multi_stage else 2.0)


def publish(bridge, audio, item, elapsed):
    if "compute_seconds" in inspect.signature(bridge.publish).parameters:
        bridge.publish(audio, *item, compute_seconds=elapsed)
    else:
        bridge.publish(audio, *item)


def simulate(audio, bridge, compute_s):
    rate = audio.sample_rate
    step = rate // 50
    source = np.full((step, 2), .1, dtype=np.float32)
    output = np.zeros_like(source)
    chunk = np.empty((audio.window, 2), dtype=np.float32)
    completed = np.full((audio.hop, 2), .2, dtype=np.float32)
    next_job = None
    sequence = 0
    audible = False
    gaps = 0
    start = None
    for frame in range(0, 79 * rate, step):
        bridge.capture(source, step, TIMES, None)
        if next_job and frame >= next_job[0]:
            publish(bridge, completed, next_job[1], next_job[2])
            next_job = None
        if next_job is None and sequence < len(compute_s):
            item = bridge.take(chunk)
            if item is not None:
                elapsed = compute_s[sequence]
                next_job = (frame + round(elapsed * rate), item, elapsed)
                sequence += 1
        bridge.playback(output, step, TIMES, None)
        val = int(np.count_nonzero(output[:, 0]))
        if audible:
            gaps += step - val
        elif val:
            audible = True
            start = (frame + step - val) / rate
    stats = bridge.stats()
    stats.pop("latency_s")  # Callback timing is simulated by the loop counter here.
    return {"first_sound_s": start, "gap_frames": gaps, "gap_s": gaps / rate, **stats}


def actual(audio, models, bridge, path, voice, duration):
    rate = audio.sample_rate
    step = rate // 50
    source, source_rate = sf.read(path, dtype="float32", always_2d=True)
    source = resample(source, source_rate, rate)
    source = np.tile(source, (int(duration * rate / len(source)) + 1, 1))
    callback_audio = np.zeros((step, 2), dtype=np.float32)
    chunk = np.empty((audio.window, 2), dtype=np.float32)
    stop = threading.Event()

    def callbacks():
        start = time.monotonic()
        for frame in range(0, round(duration * rate), step):
            if stop.wait(max(0, start + frame / rate - time.monotonic())):
                return
            bridge.capture(source[frame:frame + step], step, TIMES, None)
            bridge.playback(callback_audio, step, TIMES, None)

    fade = Crossfade(audio)
    generation = -1
    samples = []
    with Pipeline(audio, models, voice) as pipeline:
        thread = threading.Thread(target=callbacks)
        thread.start()
        try:
            while thread.is_alive():
                item = bridge.take(chunk)
                if item is None:
                    time.sleep(.008)
                    continue
                if generation != item[0]:
                    fade.reset()
                    pipeline.reset()
                    generation = item[0]
                start = time.perf_counter()
                converted = pipeline.process(chunk)
                output = fade.push(converted)
                elapsed = time.perf_counter() - start
                publish(bridge, output, item, elapsed)
                row = {"compute_s": elapsed, "rtf": elapsed / (audio.hop / rate),
                       "tracks": pipeline.details.get("active_tracks", 0), **bridge.stats()}
                print(json.dumps(row), flush=True)
                samples.append(row)
        finally:
            stop.set()
            thread.join()
    assert samples and bridge.stats()["latency_s"] is not None
    return {"duration_s": duration, "windows": samples, "final_stats": bridge.stats()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/duet.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--voice", default="zundamon")
    parser.add_argument("--duration", type=float, default=75)
    args = parser.parse_args()
    settings, models = load(args.config)
    bridge = make_bridge(settings, models)
    if args.source:
        result = actual(settings, models, bridge, args.source, args.voice, args.duration)
    else:
        profiles = {
            "intermittent_slow_window": (7.3, 11.6, 6.9, 9.4, 8.4, 11.3, 6.7, 8.0),
            "long_spike": (10.5248, 6.7974, 15.7408, 8.0, 8.0, 8.0, 8.0, 8.0),
            "isolated_late_window": (6.6, 12.2, 6.9, 7.0, 7.1, 7.2, 7.3, 7.4),
            "sustained_overload": (21.6, 26.0, 20.0, 7.0, 7.0, 7.0, 7.0, 7.0),
        }
        result = {name: simulate(settings, make_bridge(settings, models), durations)
                  for name, durations in profiles.items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

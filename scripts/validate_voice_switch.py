"""Exercise model switching with real inference and the production audio bridge."""

import argparse
import json
from pathlib import Path
from queue import SimpleQueue
import threading
import time
from types import SimpleNamespace
import weakref

import os
os.environ.setdefault("TQDM_DISABLE", "1")

import mlx.core as mx
import numpy as np
import psutil
import soundfile as sf

from zundaaudiomac.audio import Crossfade, resample
from zundaaudiomac.config import load
from zundaaudiomac.pipeline import Pipeline
from zundaaudiomac.realtime import Bridge, apply_voice_request
from zundaaudiomac.voice_models import DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/live.toml"))
    args = parser.parse_args()
    settings, models = load(args.config)
    source, rate = sf.read(args.source, always_2d=True, dtype="float32")
    source = resample(source, rate, settings.sample_rate)
    rate = settings.sample_rate
    capture_size = rate // 50
    indata = np.tile(source, (5, 1))
    buffer = np.zeros((len(indata), 2), dtype=np.float32)
    block = np.empty((settings.window, 2), dtype=np.float32)
    reports = []
    bridge = Bridge(settings)
    fade = Crossfade(settings)
    requests = SimpleQueue()
    process = psutil.Process()
    callback_time = SimpleNamespace(inputBufferAdcTime=0, currentTime=0, outputBufferDacTime=0)
    stop = threading.Event()

    def callbacks():
        start = time.monotonic()
        for i in range(0, len(indata) - capture_size + 1, capture_size):
            if stop.wait(max(0, start + i / rate - time.monotonic())):
                return
            bridge.capture(indata[i:i + capture_size], capture_size, callback_time, None)
            bridge.playback(buffer[i:i + capture_size], capture_size, callback_time, None)

    def report(record):
        reports.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    with Pipeline(settings, models) as pipeline:
        worker = threading.Thread(target=callbacks)
        worker.start()
        try:
            sequence = 0
            generation = 0
            switch_sequence = (args.model, "invalid", DEFAULT, args.model, DEFAULT)
            while sequence < len(switch_sequence) + 1:
                item = bridge.take(block)
                if item is None:
                    if not worker.is_alive():
                        raise RuntimeError("The software callback ended before processing completed")
                    time.sleep(.008)
                    continue
                if generation != item[0]:
                    fade.reset()
                    pipeline.reset()
                    generation = item[0]
                began = time.perf_counter()
                previous = weakref.ref(pipeline.voice.engine.net_g)
                if sequence:
                    requests.put(switch_sequence[sequence - 1])
                    apply_voice_request(pipeline, requests, report)
                switched = previous() is None
                begin_inference = time.perf_counter()
                converted = pipeline.process(block)
                stitched = fade.push(converted)
                bridge.publish(stitched, *item)
                elapsed = time.perf_counter() - began
                report({"window": sequence + 1, "voice": pipeline.voice.model.key,
                        "switch_s": round(begin_inference - began, 3), "old_model_released": switched,
                        "rtf": round(elapsed / (settings.hop / rate), 3),
                        "memory_mib": round(process.memory_info().rss / 1024**2),
                        "mlx_active_mib": round(mx.get_active_memory() / 1024**2),
                        "peak": float(np.max(abs(stitched))), **bridge.stats()})
                sequence += 1
        finally:
            stop.set()
            worker.join()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "software-switch.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    used = np.flatnonzero(np.any(buffer != 0, axis=1))
    if len(used):
        sf.write(args.output / "software-switch.wav", buffer[used[0]:used[-1] + 1], rate, subtype="PCM_24")
    assert np.isfinite(buffer).all() and np.max(abs(buffer)) > .005
    windows = [row for row in reports if "window" in row]
    assert [row["voice"] for row in windows] == [DEFAULT, args.model, args.model, DEFAULT, args.model, DEFAULT]
    assert all(row["old_model_released"] for row in windows if row["window"] in (2, 4, 5, 6))
    assert max(row["peak"] for row in windows) <= .950001


if __name__ == "__main__":
    main()

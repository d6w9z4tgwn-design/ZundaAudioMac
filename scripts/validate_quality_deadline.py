"""Run from the project root with the project's Python interpreter."""
import argparse
import gc
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

# Match the realtime CLI before loading NumPy, FAISS or MLX.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TQDM_DISABLE"):
    os.environ.setdefault(variable, "1")

import mlx.core as mx
import numpy as np
import soundfile as sf

from zundaaudiomac.audio import resample, stereo
from zundaaudiomac.config import load
from zundaaudiomac.pipeline import Pipeline

root = Path(__file__).resolve().parents[1]
audio, models = load(root / "config/quality.toml")
samples, rate = sf.read(root / "output/checks/so-easy-loop.wav", dtype="float32", always_2d=True)
samples = resample(stereo(samples), rate, audio.sample_rate)


def render(pipeline, windows, paced):
    results = []
    next_input = time.perf_counter()
    for index in range(windows + 1):
        if index == 1:
            pipeline.reset()
            next_input = time.perf_counter()
        if paced:
            time.sleep(max(0, next_input - time.perf_counter()))
        start = max(0, index - 1) * audio.hop % len(samples)
        chunk = samples[start:start + audio.window]
        if len(chunk) < audio.window:
            chunk = np.concatenate((chunk, samples[:audio.window - len(chunk)]))
        assert np.all(np.max(abs(chunk.reshape(120, -1)), axis=1) > 0)
        mx.random.seed(131 + index)
        started = time.perf_counter()
        output = pipeline.process(chunk)
        results.append((time.perf_counter() - started, output))
        next_input += audio.hop / audio.sample_rate
        assert pipeline.details["active_tracks"] == 2
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare dense and compact high-quality inference on So Easy.")
    parser.add_argument("--windows", type=int, default=3, help="number of successive 10-second hops")
    parser.add_argument("--paced", action="store_true", help="supply input on the realtime hop schedule")
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("--windows must be positive")
    with patch("zundaaudiomac.roformer_linear.compact_projections", lambda _: None):
        with Pipeline(audio, models) as pipeline:
            before = render(pipeline, args.windows, args.paced)
    del pipeline
    gc.collect()
    mx.clear_cache()
    with Pipeline(audio, models) as pipeline:
        after = render(pipeline, args.windows, args.paced)
    for index, ((old, reference), (new, result)) in enumerate(zip(before, after)):
        np.testing.assert_array_equal(result, reference)
        print(json.dumps({"window": index, "before_seconds": old, "after_seconds": new,
                          "within_10s": new <= 10, "max_abs_difference": 0.0}), flush=True)
    assert all(seconds <= 10 for seconds, _ in after[1:]), "steady-state deadline missed"

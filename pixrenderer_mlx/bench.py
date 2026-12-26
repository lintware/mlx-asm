import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .pipeline import PixRenderer
from .weights import read_config

VARIANTS = {
    "baseline": {"ops": "mlx", "bake": False},
    "metal": {"ops": "metal"},
    "metal-q8": {"ops": "metal", "bits": 8},
    "metal-q8-kv8": {"ops": "metal", "bits": 8, "kv_bits": 8},
    "metal-q8-kv8-fast": {"ops": "metal", "bits": 8, "kv_bits": 8, "fast": True},
    "mlx-q8": {"ops": "mlx", "bits": 8},
    "auto-q8-kv8": {"ops": "auto", "bits": 8, "kv_bits": 8},
}


def on_battery():
    if sys.platform != "darwin":
        return False
    return "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def synthetic_inputs(shape):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, shape, np.uint8)


def load_inputs(a, renderer):
    if a.structure:
        from .video import read_image, read_video

        text = mx.load(a.text)["text"]
        return read_video(a.structure), read_image(a.first_frame), text
    shape = renderer.frame_shape
    text = np.random.default_rng(1).normal(size=(140, 4096)).astype(np.float32) * 0.1
    return synthetic_inputs((57, *shape)), synthetic_inputs(shape), text


def noise_tape(renderer, frames, seed):
    size = ((frames + 2) // 4 + 1, *renderer.transformer.latent_size, renderer.transformer.latent_dim)
    return mx.random.normal(size, key=mx.random.key(seed))


def psnr(got, want):
    error = np.mean((got.astype(np.float64) - want.astype(np.float64)) ** 2)
    return 99.0 if error == 0 else float(10 * np.log10(255.0**2 / error))


def run(a):
    options = dict(VARIANTS[a.variant])
    stream_options = {name: options.pop(name) for name in ("kv_bits", "fast") if name in options}
    start = time.perf_counter()
    renderer = PixRenderer.from_pretrained(a.weights, **options)
    parts = (renderer.transformer, renderer.structure_encoder, renderer.appearance_encoder, renderer.readout)
    mx.eval([part.parameters() for part in parts])
    loaded = time.perf_counter() - start
    structure, image, text = load_inputs(a, renderer)
    size = 9 + 12 * (a.blocks + 4)
    if len(structure) < size:
        structure = np.concatenate([structure] * (size // len(structure) + 1))
    structure = structure[:size]
    mx.clear_cache()
    weights = mx.get_active_memory()
    mx.reset_peak_memory()
    start = time.perf_counter()
    stream = renderer.stream(
        text=text, first_frame=image, num_frames=size, noise=noise_tape(renderer, size, a.seed), **stream_options
    )
    times, frames, done = [], [], 0
    while done < size:
        begun = time.perf_counter()
        out = np.array(stream.render(structure[done : done + stream.next_frames]))
        times.append(time.perf_counter() - begun)
        if not done:
            first = time.perf_counter() - start
        frames.append(out)
        done += len(out)
    steady = times[5:] or times[1:]
    frames = np.concatenate(frames)
    result = {
        "variant": a.variant,
        "device": mx.device_info().get("device_name", "cpu"),
        "mlx": mx.__version__,
        "load_s": round(loaded, 2),
        "first_block_s": round(first, 2),
        "block_ms_median": round(statistics.median(steady) * 1000, 1),
        "block_ms_range": [round(min(steady) * 1000, 1), round(max(steady) * 1000, 1)],
        "fps": round(12 / statistics.median(steady), 3),
        "weights_gb": round(weights / 1e9, 2),
        "stream_memory_gb": round(stream.memory.nbytes() / 1e9, 2),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    reference = Path(a.out) / "baseline.npy"
    if a.variant == "baseline":
        np.save(reference, frames)
    elif reference.exists():
        result["psnr_vs_baseline"] = round(psnr(frames, np.load(reference)), 2)
    with open(Path(a.out) / "results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(prog="python -m pixrenderer_mlx.bench")
    p.add_argument("--weights", required=True)
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--structure")
    p.add_argument("--first-frame")
    p.add_argument("--text")
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", default="bench-out")
    p.add_argument("--allow-battery", action="store_true")
    a = p.parse_args()
    if not mx.metal.is_available():
        p.error("this benchmark needs an Apple GPU")
    if on_battery() and not a.allow_battery:
        p.error("this Mac runs on battery, connect it to power first")
    if (a.structure or a.first_frame or a.text) and not (a.structure and a.first_frame and a.text):
        p.error("give --structure, --first-frame and --text together, or none of them")
    read_config(a.weights)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.variant:
        return run(a)
    for variant in VARIANTS:
        command = [sys.executable, "-m", "pixrenderer_mlx.bench", "--variant", variant, *sys.argv[1:]]
        subprocess.run(command, check=False)


if __name__ == "__main__":
    main()

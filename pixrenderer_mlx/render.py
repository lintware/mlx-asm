import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .pipeline import MIN_STRENGTH, PixRenderer
from .text_encoder import cached_prompt
from .video import VideoWriter, read_image, read_video


def parse():
    p = argparse.ArgumentParser(prog="python -m pixrenderer_mlx.render")
    p.add_argument("--weights", required=True)
    p.add_argument("--text-encoder")
    p.add_argument("--prompt-cache", default=str(Path.home() / ".cache" / "pixrenderer_mlx" / "prompts"))
    p.add_argument("--structure", required=True)
    p.add_argument("--prompt", required=True)
    look = p.add_mutually_exclusive_group()
    look.add_argument("--first-frame")
    look.add_argument("--reference-image")
    p.add_argument("--out", default="render.mp4")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--crop", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--bits", type=int, choices=(8,))
    p.add_argument("--kv-bits", type=int, choices=(8,))
    p.add_argument("--ops", choices=("auto", "mlx", "metal"), default="auto")
    p.add_argument("--side-by-side", action="store_true")
    a = p.parse_args()
    if a.strength != 0 and not MIN_STRENGTH <= a.strength <= 1:
        p.error(f"--strength goes from {MIN_STRENGTH} to 1, or is 0 to ignore the structure")
    return a


def main():
    a = parse()
    prompt = Path(a.prompt).read_text().strip() if a.prompt.endswith(".txt") else a.prompt
    text = cached_prompt(prompt, a.prompt_cache, a.text_encoder)
    renderer = PixRenderer.from_pretrained(a.weights, a.ops, a.bits)
    size = renderer.frame_shape[:2]
    structure = read_video(a.structure, a.max_frames, size, a.crop)
    options = {"text": text, "strength": a.strength, "seed": a.seed, "fast": a.fast, "kv_bits": a.kv_bits}
    if a.first_frame:
        options["first_frame"] = read_image(a.first_frame, size, a.crop)
    if a.reference_image:
        options["reference_image"] = read_image(a.reference_image, size, a.crop)
    done, first, start = 0, 0, 0.0
    with VideoWriter(a.out) as video:
        for frames in renderer.render(structure, **options):
            source = structure[done : done + len(frames)]
            video.write(np.concatenate([source, frames], axis=2) if a.side_by_side else frames)
            done += len(frames)
            speed = f", {(done - first) / (time.perf_counter() - start):.2f} FPS" if first else ""
            sys.stdout.write(f"\r{done}/{len(structure)} frames{speed}")
            sys.stdout.flush()
            if not first:
                first, start = done, time.perf_counter()
    print(f"\nwrote {a.out}, peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

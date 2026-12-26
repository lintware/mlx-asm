import argparse
import functools
import json
import time

import mlx.core as mx
import numpy as np

from . import pipeline
from .memory import StreamMemory
from .metal_ops import make_ops
from .pipeline import PixRenderer
from .text_encoder import TextEncoder
from .weights import build_convolutional, build_transformer, read_config, read_state


def fastest_ops(threads=12):
    if mx.metal.is_available():
        return make_ops()
    from .host_blas import install

    return install(threads)


def compare(got, want):
    a, b = (np.asarray(x, dtype=np.float64).ravel() for x in (got, want))
    return {
        "max_abs": round(float(np.abs(a - b).max()), 6),
        "mean_abs": round(float(np.abs(a - b).mean()), 7),
        "cosine": round(float(a @ b / np.sqrt((a @ a) * (b @ b))), 7),
    }


def psnr(got, want):
    a, b = (np.clip(np.asarray(x, dtype=np.float64), -1, 1) for x in (got, want))
    return round(float(10 * np.log10(4.0 / max(np.mean((a - b) ** 2), 1e-12))), 2)


def report(name, values):
    print(json.dumps({"check": name, **values}), flush=True)


def host(x):
    return np.array(x.astype(mx.float32))


def latent(x):
    return np.moveaxis(x[0], 0, -1)


def check_text(folder, reference, prompt):
    fastest_ops()
    known = np.load(reference)
    encoder = TextEncoder(folder)
    prompt_ids = encoder.tokenize(prompt)
    report("tokenizer", {"same_ids": prompt_ids == known["ids"].tolist()})
    start = time.perf_counter()
    mx.reset_peak_memory()
    got = host(encoder.encode_ids(known["ids"].tolist()))
    took = {"seconds": round(time.perf_counter() - start, 1), "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}
    report("text encoder", {**compare(got, known["text"]), **took})


def rounded_pixels(frames):
    return mx.array(frames).astype(mx.bfloat16) / 127.5 - 1.0


def check_convolutional(folder, reference, kind):
    config, ops, known = read_config(folder), fastest_ops(threads=4), np.load(reference)
    dtype = getattr(mx, kind)
    structure, appearance, readout = build_convolutional(folder, config, ops, dtype, dtype)
    wanted = latent(known["structure_latent_f32"])
    video, image = known["structure"][:9], known["image"][None]
    report(f"structure encoder {kind}", compare(host(structure(rounded_pixels(video))[0]), wanted))
    if kind == "float32":
        exact = host(structure(pipeline.to_pixels(video))[0])
        report("structure encoder float32, exact pixels", compare(exact, wanted))
    wanted = latent(known["appearance_latent_f32"])
    report(f"appearance encoder {kind}", compare(host(appearance(rounded_pixels(image))), wanted))
    wanted = known["readout_f32"][:5].transpose(0, 2, 3, 1)
    if kind == "float32":
        official = known["frames_0"][:5].transpose(0, 2, 3, 1)
        report("readout, official bfloat16", {**compare(official, wanted), "psnr": psnr(official, wanted)})
    tokens = mx.array(known["readout_tokens"]).reshape(3, 22, 40, -1)[:2]
    frames = host(readout.decode(tokens)[0])
    report(f"readout {kind}", {**compare(frames, wanted), "psnr": psnr(frames, wanted)})


def widen(model):
    for name in ("patch_embedding", "role_embedding", "text_embedding", "time_embedding", "time_projection"):
        part = model[name]
        for module in part if isinstance(part, list) else [part]:
            module.set_dtype(mx.float32)


def imitate_int8(model):
    for block in model.blocks:
        for owner in (block.self_attn, block.cross_attn, block.ffn):
            names = "qkvo" if owner is not block.ffn else (0, 2)
            for name in names:
                layer = owner[name]
                layer.weight = mx.dequantize(*mx.quantize(layer.weight, 64, 8), 64, 8).astype(mx.bfloat16)
        mx.eval(block.parameters())


def check_stream(folder, reference, text_reference, bits, kv_bits, save, limit):
    config, ops, known = read_config(folder), fastest_ops(), np.load(reference)
    transformer = build_transformer(folder, config, ops)
    if bits:
        imitate_int8(transformer)
    if not mx.metal.is_available():
        widen(transformer)
        pipeline.StreamMemory = functools.partial(narrow_memory, StreamMemory)
    renderer = PixRenderer(config, ops, transformer, *build_convolutional(folder, config, ops))
    mx.reset_peak_memory()
    stream = renderer.stream(
        text=np.load(text_reference)["text"],
        first_frame=known["image"],
        num_frames=len(known["structure"]),
        noise=mx.array(latent(known["noise"])),
        kv_bits=kv_bits,
    )
    done, saved, tag = 0, {}, f"weights {bits or 16} bit, memory {kv_bits or 16} bit"
    while done < (limit or len(known["structure"])):
        block, start = stream.block, time.perf_counter()
        part = known["structure"][done : done + stream.next_frames]
        frames = host(stream.render(part, as_uint8=False))
        wanted = known[f"frames_{block}"].transpose(0, 2, 3, 1)
        report(
            f"block {block}, {tag}",
            {
                "latent": compare(host(stream.unsaved[2]), latent(known[f"latent_{block}"])),
                "frames": {**compare(frames, wanted), "psnr": psnr(frames, wanted)},
                "seconds": round(time.perf_counter() - start, 1),
                "memory_gb": round(stream.memory.nbytes() / 1e9, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            },
        )
        saved[f"frames_{block}"] = frames
        done += len(part)
    if save:
        np.savez(save, **saved)


def narrow_memory(build, *args, dtype=None, **options):
    return build(*args, dtype=mx.bfloat16, **options)


def check_weights(folder):
    state = read_state(f"{folder}/streaming", "structure_encoder")
    fixed = [x for name, x in state.items() if name.endswith("short_time.weight")]
    report("shortcut weights", {"count": len(fixed), "all_half": all(mx.all(x == 0.5).item() for x in fixed)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("text", "convolutional", "stream"))
    p.add_argument("--weights")
    p.add_argument("--text-encoder")
    p.add_argument("--reference", required=True)
    p.add_argument("--text-reference")
    p.add_argument("--bits", type=int, choices=(8,))
    p.add_argument("--kv-bits", type=int, choices=(8,))
    p.add_argument("--kind", choices=("float32", "bfloat16", "float16"), default="float32")
    p.add_argument("--prompt")
    p.add_argument("--save")
    p.add_argument("--frames", type=int, choices=(9, 21))
    a = p.parse_args()
    if a.part == "text":
        check_text(a.text_encoder, a.reference, open(a.prompt).read().strip())
    elif a.part == "convolutional":
        check_weights(a.weights)
        check_convolutional(a.weights, a.reference, a.kind)
    else:
        check_stream(a.weights, a.reference, a.text_reference, a.bits, a.kv_bits, a.save, a.frames)


if __name__ == "__main__":
    main()

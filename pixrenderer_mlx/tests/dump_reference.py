import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("text", "stream"))
    p.add_argument("--reference", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--wan")
    p.add_argument("--example", default="coast")
    p.add_argument("--look", default="morning")
    p.add_argument("--frames", type=int, default=21)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--out", required=True)
    return p.parse_args()


def full(x):
    return x.detach().float().cpu().numpy()


def dump_text(a, example):
    from pixrenderer.models.text_encoder import TextEncoder

    encoder = TextEncoder.from_wan(f"{a.wan}/models_t5_umt5-xxl-enc-bf16.pth", f"{a.wan}/google/umt5-xxl")
    prompt = (example / f"{a.look}.txt").read_text().strip()
    ids = encoder.tokenizer([encoder.clean(prompt)]).input_ids[0]
    start = time.perf_counter()
    text = encoder(prompt)
    print(f"text seconds {time.perf_counter() - start:.1f} shape {tuple(text.shape)}")
    np.savez(a.out, text=full(text), ids=np.array(ids))


def dump_stream(a, example):
    from pixrenderer import PixRenderer
    from pixrenderer.video import read_image, read_video

    text = torch.from_numpy(np.load(Path(a.out).with_name("ref_text.npz"))["text"]).to(torch.bfloat16)
    structure, _ = read_video(example / "structure.mp4", a.frames, fps=24)
    image = read_image(example / f"{a.look}.jpg")
    renderer = PixRenderer.from_pretrained(a.weights, text_encoder=None, device="cpu")
    out = {"structure": structure, "image": image}

    with torch.inference_mode():
        pixels = renderer.to_pixels(structure[:9]).permute(3, 0, 1, 2)[None].float()
        out["structure_latent_f32"] = full(renderer.structure_encoder.float()(pixels))
        renderer.structure_encoder.to(torch.bfloat16)
        reference = renderer.to_pixels(image).permute(2, 0, 1)[None, :, None].float()
        out["appearance_latent_f32"] = full(renderer.appearance_encoder.float()(reference))
        renderer.appearance_encoder.to(torch.bfloat16)

    model, hidden = renderer.transformer, []
    velocity = model.velocity

    def record(state, *rest):
        hidden.append(full(state))
        value = velocity(state, *rest)
        print(f"step {len(hidden)} at {time.perf_counter() - start:.1f}s", flush=True)
        return value

    model.velocity = record
    start = time.perf_counter()
    stream = renderer.stream(prompt=text, first_frame=image, seed=a.seed, num_frames=len(structure))
    out["noise"], out["reference_latent"] = full(stream.noise), full(stream.anchor)
    done = 0
    while done < len(structure):
        begun, block = time.perf_counter(), stream.block
        part = structure[done : done + stream.next_frames]
        frames = stream.render(torch.from_numpy(part), as_uint8=False)
        out[f"latent_{block}"] = full(stream.unsaved[2])
        out[f"frames_{block}"] = full(frames)
        out[f"readout_state_{block}"] = full(stream.readout_state)
        print(f"block {block} seconds {time.perf_counter() - begun:.1f}", flush=True)
        done += len(part)
    for i, state in enumerate(hidden):
        out[f"hidden_{i}"] = state.astype(np.float16)

    with torch.inference_mode():
        state, frames = None, []
        tokens = torch.from_numpy(hidden[3]).view(1, 3, *model.grid, model.dim)
        for item in tokens.split(1, dim=1):
            video, state = renderer.readout(item, state)
            frames.append(video[0])
        out["readout_f32"] = full(torch.cat(frames))
        out["readout_tokens"] = hidden[3]
    np.savez(a.out, **out)


def main():
    a = parse()
    sys.path.insert(0, a.reference)
    torch.set_num_threads(a.threads)
    example = Path(a.reference) / "examples" / a.example
    (dump_text if a.stage == "text" else dump_stream)(a, example)


if __name__ == "__main__":
    main()

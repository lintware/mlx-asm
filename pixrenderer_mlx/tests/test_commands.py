import json
import sys
from argparse import Namespace

import cv2
import mlx.core as mx
import numpy as np
import pytest

from pixrenderer_mlx import bench, host_blas, render, text_encoder
from pixrenderer_mlx.convert import convert_renderer
from pixrenderer_mlx.pipeline import PixRenderer
from pixrenderer_mlx.video import VideoWriter, read_video

CONFIG = {
    "common": {
        "transformer": {
            "dim": 128, "ffn_dim": 256, "num_heads": 1, "num_layers": 2, "latent_dim": 48, "text_dim": 4096,
            "text_tokens": 160, "time_dim": 16, "eps": 1e-6, "latent_size": [4, 6], "num_basis": 16, "shift": 5.0,
        },
        "shift": 5.0,
        "window_latents": 41,
    },
    "streaming": {
        "mode": "streaming", "num_steps": [4, 4], "last_step": 0.1, "block_frames": 3, "recent_frames": 9,
        "max_distance": 38, "fast": {"num_steps": [4, 3], "recent_frames": 4},
    },
}


@pytest.fixture(autouse=True)
def fast_convolutions(upstream, monkeypatch):
    if not mx.metal.is_available():
        monkeypatch.setattr(mx, "conv2d", host_blas.conv2d)


@pytest.fixture(scope="module")
def weights(upstream, tmp_path_factory):
    import torch
    from pixrenderer.models.encoders import AppearanceEncoder, StructureEncoder
    from pixrenderer.models.readout import PixelReadout
    from pixrenderer.models.transformer import RendererTransformer
    from safetensors.torch import save_file

    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("weights")
    parts = {
        "streaming/transformer-00001-of-00001": RendererTransformer(**CONFIG["common"]["transformer"]),
        "streaming/structure_encoder": StructureEncoder(),
        "streaming/readout": PixelReadout(128),
        "encoders/appearance_encoder": AppearanceEncoder(),
    }
    for name, module in parts.items():
        file = folder / f"{name}.safetensors"
        file.parent.mkdir(exist_ok=True)
        kind = torch.bfloat16 if "transformer" in name else torch.float32
        save_file({key: x.to(kind).contiguous() for key, x in module.state_dict().items()}, file)
    (folder / "config.json").write_text(json.dumps(CONFIG))
    return folder


def clip(frames):
    return np.random.default_rng(0).integers(0, 256, (frames, 64, 96, 3), np.uint8)


@pytest.mark.parametrize("bits", [None, 8])
def test_converted_weights_render_the_same(weights, tmp_path, bits):
    convert_renderer(weights, tmp_path / "out", bits)
    text = np.random.default_rng(1).normal(size=(9, 4096)).astype(np.float32)
    clips = []
    for folder, asked in ((weights, bits), (tmp_path / "out", None)):
        renderer = PixRenderer.from_pretrained(folder, "mlx", asked)
        clips.append(np.concatenate(list(renderer.render(clip(13), text=text, first_frame=clip(1)[0]))))
    np.testing.assert_array_equal(*clips)


def test_render_command(weights, tmp_path, monkeypatch):
    with VideoWriter(tmp_path / "structure.mp4") as video:
        video.write(clip(14))
    cv2.imwrite(str(tmp_path / "first.png"), clip(1)[0])
    prompt = "a  van &amp; the sea"
    file = text_encoder.prompt_file(tmp_path / "prompts", prompt)
    file.parent.mkdir()
    mx.save_safetensors(str(file), {"text": mx.random.normal((9, 4096))})
    arguments = {
        "--weights": weights, "--structure": tmp_path / "structure.mp4", "--first-frame": tmp_path / "first.png",
        "--prompt": "a van & the sea", "--prompt-cache": tmp_path / "prompts", "--out": tmp_path / "out.mp4",
        "--kv-bits": 8, "--bits": 8, "--ops": "mlx",
    }
    monkeypatch.setattr(sys, "argv", ["render", *[str(x) for pair in arguments.items() for x in pair]])
    render.main()
    assert read_video(tmp_path / "out.mp4", size=(64, 96)).shape == (14, 64, 96, 3)


def test_unknown_prompt_needs_the_encoder(tmp_path):
    with pytest.raises(FileNotFoundError, match="not cached"):
        text_encoder.cached_prompt("new", tmp_path)


def test_benchmark(weights, tmp_path):
    for variant in ("baseline", "mlx-q8"):
        bench.run(
            Namespace(
                variant=variant, weights=weights, structure=None, first_frame=None, text=None, blocks=1, seed=1,
                out=str(tmp_path),
            )
        )
    lines = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert lines[0]["weights_gb"] >= lines[1]["weights_gb"]
    assert lines[1]["psnr_vs_baseline"] > 25


def test_text_encoder(upstream, tmp_path, monkeypatch):
    import torch
    from pixrenderer.models.text_encoder import TextEncoder

    torch.manual_seed(0)
    model = TextEncoder(50, 128, 96, 64, 2).to(torch.bfloat16).float().eval()
    groups = {0: {"token_embedding.weight": model.token_embedding.weight}, 99: {"norm.weight": model.norm.weight}}
    for i, block in enumerate(model.blocks):
        groups[i + 1] = block.state_dict()
    for place, tensors in groups.items():
        arrays = {name: mx.array(x.detach().numpy()).astype(mx.bfloat16) for name, x in tensors.items()}
        mx.save_safetensors(str(tmp_path / f"text_encoder-{place:02d}.safetensors"), arrays)
    ids = torch.randint(0, 50, (1, 140))
    x = model.token_embedding(ids)
    for block in model.blocks:
        x = block(x, torch.ones(1, 140))
    want = model.norm(x)[0].detach().numpy()
    got = np.array(text_encoder.TextEncoder(tmp_path).encode_ids(ids[0].tolist()).astype(mx.float32))
    assert np.abs(got - want).max() < 0.005 * np.abs(want).max()

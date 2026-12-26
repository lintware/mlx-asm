import mlx.core as mx
import numpy as np
import pytest

from pixrenderer_mlx import schedule
from pixrenderer_mlx.encoders import AppearanceEncoder, StructureEncoder
from pixrenderer_mlx.ops import MlxOps
from pixrenderer_mlx.pipeline import PixRenderer
from pixrenderer_mlx.readout import PixelReadout
from pixrenderer_mlx.transformer import RendererTransformer
from pixrenderer_mlx.weights import head_intervals, load_into, quantize_blocks, remap_convolutional, remap_transformer

TINY = {
    "dim": 96, "ffn_dim": 192, "num_heads": 2, "num_layers": 3, "latent_dim": 48, "text_dim": 16,
    "text_tokens": 8, "time_dim": 16, "latent_size": (4, 6), "num_basis": 16,
}
CONFIG = {
    "mode": "streaming", "shift": 5.0, "window_latents": 41, "num_steps": [4, 4], "last_step": 0.1,
    "block_frames": 3, "recent_frames": 9, "max_distance": 38, "fast": {"num_steps": [4, 3], "recent_frames": 4},
}


def arrays(module):
    return {name: mx.array(x.detach().numpy()) for name, x in module.state_dict().items()}


def load(model, module, remap):
    return load_into(model, arrays(module), remap, mx.float32)


def host(x):
    return np.array(x)


@pytest.fixture
def pair(upstream):
    import torch
    from pixrenderer.models.encoders import AppearanceEncoder as Appearance
    from pixrenderer.models.encoders import StructureEncoder as Structure
    from pixrenderer.models.readout import PixelReadout as Readout
    from pixrenderer.models.transformer import RendererTransformer as Transformer

    torch.manual_seed(0)
    small = (8, 16, 32)
    parts = [Transformer(**TINY), Structure(small), Appearance(small), Readout(96, 4, 12, 8)]
    torch.nn.init.normal_(parts[0].role_embedding.weight, std=0.2)
    torch.nn.init.normal_(parts[3].motion[-1].weight, std=0.1)
    for part in parts:
        part.eval().requires_grad_(False)
    ops = MlxOps()
    model = load(RendererTransformer(ops, **TINY), parts[0], remap_transformer)
    ported = [
        model,
        load(StructureEncoder(small), parts[1], remap_convolutional),
        load(AppearanceEncoder(small), parts[2], remap_convolutional),
        load(PixelReadout(ops, 96, 4, 12, 8), parts[3], remap_convolutional),
    ]
    return parts, PixRenderer(CONFIG, ops, *ported)


def test_schedule(upstream):
    import torch
    from pixrenderer.models.interval_head import IntervalHead
    from pixrenderer.schedule import interval_times

    for steps in (3, 4):
        assert schedule.interval_times(steps) == interval_times(steps)
    head = IntervalHead(8, 4, 128)
    start, end = np.array([1000.0, 913.0, 499.0, 0.0]), np.array([0.0, 733.0, 300.0, 0.0])
    want = head.coefficients(torch.tensor(start), torch.tensor(end)).numpy()
    np.testing.assert_allclose(schedule.interval_coefficients(start, end), want, atol=1e-7)


def test_encoders(pair):
    import torch
    from pixrenderer.models.encoders import TemporalCache

    parts, renderer = pair
    video = np.random.default_rng(0).uniform(-1, 1, (21, 64, 96, 3)).astype(np.float32)
    cache, slots = TemporalCache(), None
    for part in (video[:9], video[9:]):
        want = parts[1](torch.from_numpy(part).permute(3, 0, 1, 2)[None], cache)[0].permute(1, 2, 3, 0).numpy()
        got, slots = renderer.structure_encoder(mx.array(part), slots)
        np.testing.assert_allclose(host(got), want, atol=2e-5)
    want = parts[2](torch.from_numpy(video[:1]).permute(3, 0, 1, 2)[None])[0].permute(1, 2, 3, 0).numpy()
    np.testing.assert_allclose(host(renderer.appearance_encoder(mx.array(video[:1]))), want, atol=2e-5)


def test_readout(pair):
    import torch

    parts, renderer = pair
    tokens = np.random.default_rng(1).normal(size=(5, 2, 3, 96)).astype(np.float32)
    want, _ = parts[3](torch.from_numpy(tokens)[None])
    got, _ = renderer.readout.decode(mx.array(tokens))
    np.testing.assert_allclose(host(got), want[0].permute(0, 2, 3, 1).numpy(), atol=2e-5)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize(
    "options",
    [{}, {"bake": True}, {"strength": 0.5, "look": "reference_image"}, {"strength": 0.0, "look": None}],
)
def test_stream(pair, monkeypatch, fast, options):
    import torch
    from pixrenderer import PixRenderer as Upstream
    from pixrenderer import pipeline

    monkeypatch.setattr(pipeline, "HEIGHT", 64)
    monkeypatch.setattr(pipeline, "WIDTH", 96)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: torch.enable_grad())
    parts, renderer = pair
    options = dict(options)
    if options.pop("bake", False):
        renderer.transformer.head.head.bake(head_intervals(CONFIG))
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (64, 96, 3), np.uint8)
    look = {options.pop("look", "first_frame"): image}
    look.pop(None, None)
    text = rng.normal(size=(5, 16)).astype(np.float32)
    frames = 9 + 12 * 16 + 4
    video = rng.integers(0, 256, (frames, 64, 96, 3), np.uint8)
    shared = {"num_frames": frames, "fast": fast, **look, **options}
    theirs = Upstream(CONFIG, *parts).stream(prompt=torch.from_numpy(text), **shared)
    drawn = (theirs.noise, theirs.structure_noise)
    tapes = [None if x is None else mx.array(x[0].permute(1, 2, 3, 0).numpy()) for x in drawn]
    ours = renderer.stream(text=text, noise=tapes[0], structure_noise=tapes[1], **shared)
    done, worst = 0, 0.0
    while done < frames:
        part = video[done : done + ours.next_frames]
        want = theirs.render(torch.from_numpy(part), as_uint8=False).permute(0, 2, 3, 1).numpy()
        worst = max(worst, np.abs(host(ours.render(part, as_uint8=False)) - want).max())
        done += len(part)
    assert ours.ended and theirs.ended
    assert worst < 1e-3


def test_quantized_stream_stays_close(pair):
    _, renderer = pair
    rng = np.random.default_rng(4)
    video, text = rng.integers(0, 256, (21, 64, 96, 3), np.uint8), rng.normal(size=(5, 16)).astype(np.float32)
    want = np.concatenate(list(renderer.render(video, text=text))).astype(int)
    small = renderer.stream(text=text, num_frames=21, kv_bits=8)
    full = renderer.stream(text=text, num_frames=21)
    assert small.memory.nbytes() < 0.3 * full.memory.nbytes()
    got = np.concatenate(list(renderer.render(video, text=text, kv_bits=8))).astype(int)
    assert np.abs(got - want).mean() < 1.0


def test_lengths_and_errors(pair):
    _, renderer = pair
    text = np.zeros((2, 16), np.float32)
    for frames in (1, 2, 9, 10, 22):
        out = np.concatenate(list(renderer.render(np.zeros((frames, 64, 96, 3), np.uint8), text=text)))
        assert out.shape == (frames, 64, 96, 3)
    stream = renderer.stream(text=text)
    with pytest.raises(ValueError, match="uint8"):
        stream.render(np.zeros((9, 64, 96, 3), np.float32))
    with pytest.raises(ValueError, match="this block takes"):
        stream.render(np.zeros((8, 64, 96, 3), np.uint8))


def test_memory_size_is_fixed(pair):
    _, renderer = pair
    stream = renderer.stream(text=np.zeros((2, 16), np.float32))
    sizes = []
    for _ in range(16):
        stream.render(np.zeros((stream.next_frames, 64, 96, 3), np.uint8))
        sizes.append(stream.memory.nbytes())
    assert len(set(sizes[:12])) == 1
    assert len(set(sizes[13:])) == 1


def test_quantized_blocks(pair):
    _, renderer = pair
    model = quantize_blocks(renderer.transformer, group_size=32)
    assert "scales" in model.blocks[0].ffn[0]

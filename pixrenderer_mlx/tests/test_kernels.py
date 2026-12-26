import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from emulate import emulate
from pixrenderer_mlx.kernels import Kernel
from pixrenderer_mlx.memory import Int8Store
from pixrenderer_mlx.metal_ops import MetalOps
from pixrenderer_mlx.ops import MlxOps, TransposedLinear

B = mx.bfloat16


@pytest.fixture
def metal(monkeypatch):
    if not mx.metal.is_available():
        monkeypatch.setattr(Kernel, "__call__", emulate)
    return MetalOps()


@pytest.fixture(autouse=True)
def seed():
    mx.random.seed(3)


def normal(*shape, scale=1.0, dtype=B):
    return (mx.random.normal(shape) * scale).astype(dtype)


def close(got, want, cosine=0.99999, relative=0.006):
    assert got.shape == want.shape
    a = np.array(got.astype(mx.float32)).ravel().astype(np.float64)
    b = np.array(want.astype(mx.float32)).ravel().astype(np.float64)
    assert np.isfinite(a).all()
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < relative
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) > cosine


def wide(*arrays):
    return [a.astype(mx.float32) for a in arrays]


@pytest.mark.parametrize("dim", [1024, 3072])
@pytest.mark.parametrize("frames", [1, 3])
def test_modulated_norms(metal, dim, frames):
    x, y = normal(1, 9, dim, scale=4), normal(1, 9, dim)
    shift, scale, gate = (normal(frames, dim, scale=0.3) for _ in range(3))
    weight, bias = normal(dim), normal(dim)
    plain = MlxOps()
    close(metal.adaln(x, shift, scale), plain.adaln(*wide(x, shift, scale)))
    for got, want in zip(metal.add_adaln(x, y, shift, scale), plain.add_adaln(*wide(x, y, shift, scale))):
        close(got, want)
    got = metal.gated_add_norm(x, y, gate, weight, bias)
    for a, b in zip(got, plain.gated_add_norm(*wide(x, y, gate, weight, bias))):
        close(a, b)


@pytest.mark.parametrize("dim", [1024, 3072])
def test_rms_heads(metal, dim):
    x, weight, heads = normal(1, 11, dim, scale=3), normal(dim), dim // 128
    angles = mx.random.uniform(shape=(11, 64)) * 6
    rotation = (mx.cos(angles), mx.sin(angles))
    plain = MlxOps()
    close(metal.rms_heads(x, weight, heads), plain.rms_heads(*wide(x, weight), heads))
    close(metal.rms_heads(x, weight, heads, rotation), plain.rms_heads(*wide(x, weight), heads, rotation))


def layers(kind, inputs, outputs):
    layer = nn.Linear(inputs, outputs)
    layer.set_dtype(B)
    if kind == "dense":
        return TransposedLinear.from_linear(layer), layer
    quantized = nn.QuantizedLinear.from_linear(layer, 64, 8)
    exact = nn.Linear(inputs, outputs)
    exact.weight = mx.dequantize(quantized.weight, quantized.scales, quantized.biases, 64, 8)
    exact.bias = layer.bias
    return quantized, exact


@pytest.mark.parametrize("kind", ["dense", "int8"])
@pytest.mark.parametrize("rows", [256, 258])
def test_matrix_products(metal, kind, rows):
    x = normal(1, rows, 128)
    fused, exact = layers(kind, 128, 192)
    exact.set_dtype(mx.float32)
    wanted = exact(x.astype(mx.float32))
    close(metal.linear(fused, x), wanted)
    heads_layer, heads_exact = layers(kind, 128, 256)
    heads_exact.set_dtype(mx.float32)
    close(metal.linear_heads(heads_layer, x, 2), MlxOps().split_heads(heads_exact(x.astype(mx.float32)), 2))
    up, up_exact = layers(kind, 128, 192)
    down, down_exact = layers(kind, 192, 128)
    gate = normal(2, 128)
    exact_out = MlxOps().feed_forward(*wide(x), up_exact, down_exact, *wide(x, gate))
    close(metal.feed_forward(x, up, down, x, gate), exact_out)


@pytest.mark.parametrize("bits", [None, 8])
@pytest.mark.parametrize("ranges", [[(0, 80)], [(0, 7), (16, 33), (60, 20)]])
def test_attention(metal, bits, ranges):
    query, keys, values = normal(1, 3, 70, 128), normal(1, 3, 80, 128, scale=2), normal(1, 3, 80, 128)
    if bits:
        stores = [Int8Store(keys.shape, B, 44), Int8Store(values.shape, B)]
        for store, x in zip(stores, (keys, values)):
            store.write(0, 80, x)
        keys, values = (store.view() for store in stores)
    else:
        keys, values = (keys, None), (values, None)
    want = MlxOps().attention(query.astype(mx.float32), *([a if s is None else a.astype(mx.float32) * s, None]
                              if s is not None else [a.astype(mx.float32), None] for a, s in (keys, values)), ranges)
    close(metal.attention(query, keys, values, ranges), want, relative=0.012, cosine=0.9999)


@pytest.mark.parametrize("width", [1, 2])
def test_readout_grids(metal, width):
    x = normal(2, 5, 7, 8, dtype=mx.float32)
    plain = MlxOps()
    close(metal.edge_pad(x, width), plain.edge_pad(x, width), relative=1e-6)
    close(metal.edge_pad_silu(x, width), plain.edge_pad_silu(x, width), relative=1e-6)
    close(metal.upsample_edge_pad(x), plain.upsample_edge_pad(x), relative=1e-6)
    flow = normal(2, 5, 7, 2, scale=4, dtype=mx.float32)
    close(metal.warp(x, flow), plain.warp(x, flow), relative=1e-5)


@pytest.mark.parametrize("bits", [None, 8])
def test_whole_stream_on_metal_kernels(metal, monkeypatch, bits):
    from pixrenderer_mlx import metal_ops
    from pixrenderer_mlx.encoders import AppearanceEncoder, StructureEncoder
    from pixrenderer_mlx.pipeline import PixRenderer
    from pixrenderer_mlx.readout import PixelReadout
    from pixrenderer_mlx.transformer import RendererTransformer
    from pixrenderer_mlx.weights import quantize_blocks

    monkeypatch.setattr(metal_ops, "MIN_ROWS", 1)
    config = {
        "shift": 5.0, "window_latents": 41, "num_steps": [1, 1], "last_step": 0.1, "block_frames": 3,
        "recent_frames": 9, "max_distance": 38, "fast": {"num_steps": [1, 1], "recent_frames": 4},
    }
    shape = {
        "dim": 1024, "ffn_dim": 512, "num_heads": 8, "num_layers": 2, "text_dim": 16, "text_tokens": 8,
        "time_dim": 16, "latent_size": (4, 6), "num_basis": 16,
    }
    small = (8, 16, 32)

    def build(ops, bits):
        mx.random.seed(5)
        transformer = RendererTransformer(ops, **shape)
        for block in transformer.blocks:
            block.modulation = mx.random.normal((1, 6, 1024)) * 0.03
        transformer.set_dtype(B)
        if bits:
            quantize_blocks(transformer, bits)
        parts = [StructureEncoder(small), AppearanceEncoder(small), PixelReadout(ops, 1024, 8, 16, 8)]
        weights = PixelReadout(ops, 1024, 8, 16, 8)
        for conv in (m for m in weights.modules() if type(m).__name__ == "EdgeConv"):
            conv.weight = mx.random.normal(conv.weight.shape) * 0.1
        parts[2].update(weights.parameters())
        return PixRenderer(config, ops, ops.prepare(transformer), *parts)

    rng = np.random.default_rng(6)
    video, image = rng.integers(0, 256, (13, 64, 96, 3), np.uint8), rng.integers(0, 256, (64, 96, 3), np.uint8)
    text = rng.normal(size=(5, 16)).astype(np.float32)
    clips = []
    for ops in (metal, MlxOps()):
        stream = build(ops, bits).stream(text=text, first_frame=image, num_frames=13, kv_bits=bits, seed=1)
        clips.append(mx.concatenate([stream.render(video[:9], False), stream.render(video[9:], False)]))
    assert clips[1].std().item() > 0.01
    close(*clips, cosine=0.999, relative=0.04)

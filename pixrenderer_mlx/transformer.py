import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .rotary import RotaryEmbedding
from .schedule import interval_coefficients, sinusoidal_embedding

FIRST_FRAME, STRUCTURE, VIDEO, NO_REFERENCE, NO_STRUCTURE, REFERENCE_IMAGE = range(6)
REFERENCE_POSITION, VIDEO_POSITION = 0, 16


class Scale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = mx.ones((dim,))


class Affine(Scale):
    def __init__(self, dim):
        super().__init__(dim)
        self.bias = mx.zeros((dim,))


class Attention(nn.Module):
    def __init__(self, ops, dim, heads):
        super().__init__()
        self.ops, self.heads = ops, heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = Scale(dim)
        self.norm_k = Scale(dim)

    def queries(self, x, rotation=None):
        return self.ops.rms_heads(self.ops.linear(self.q, x), self.norm_q.weight, self.heads, rotation)

    def keys_values(self, x, rotation=None):
        keys = self.ops.rms_heads(self.ops.linear(self.k, x), self.norm_k.weight, self.heads, rotation)
        return keys, self.ops.linear_heads(self.v, x, self.heads)


class Block(nn.Module):
    def __init__(self, ops, dim, ffn_dim, heads):
        super().__init__()
        self.ops = ops
        self.self_attn = Attention(ops, dim, heads)
        self.norm3 = Affine(dim)
        self.cross_attn = Attention(ops, dim, heads)
        self.ffn = [nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim)]
        self.modulation = mx.zeros((1, 6, dim))

    def __call__(self, x, time, rotation, text, memory, layer, last_keys):
        ops, attn, cross = self.ops, self.self_attn, self.cross_attn
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = (self.modulation + time).transpose(1, 0, 2)
        y = ops.adaln(x, shift, scale)
        stored = memory.store(layer, *attn.keys_values(y, rotation))
        if last_keys:
            return None, stored
        attended = ops.linear(attn.o, ops.attention(attn.queries(y, rotation), *memory.read(layer)))
        x, y = ops.gated_add_norm(x, attended, gate, self.norm3.weight, self.norm3.bias)
        attended = ops.linear(cross.o, ops.attention(cross.queries(y), *text))
        x, y = ops.add_adaln(x, attended, ffn_shift, ffn_scale)
        return ops.feed_forward(x, self.ffn[0], self.ffn[2], y, ffn_gate), stored


class IntervalHead(nn.Module):
    def __init__(self, dim, out_dim, num_basis, shift):
        super().__init__()
        self.out_dim, self.num_basis, self.shift = out_dim, num_basis, shift
        self.basis_proj = nn.Linear(dim, out_dim * num_basis)

    def _contract(self, intervals):
        start, end = np.array(intervals).T
        c = mx.array(interval_coefficients(start, end, self.num_basis, self.shift))
        weight = self.basis_proj.weight.reshape(self.num_basis, -1).astype(mx.float32)
        bias = self.basis_proj.bias.reshape(self.num_basis, -1).astype(mx.float32)
        return (c @ weight).reshape(len(intervals), self.out_dim, -1).swapaxes(1, 2), c @ bias

    def bake(self, intervals):
        self.map_weight, self.map_bias = self._contract(intervals)
        self.map_times = mx.array(intervals, dtype=mx.float32)
        mx.eval(self.map_weight, self.map_bias, self.map_times)
        self.pop("basis_proj")

    def reserve_maps(self, count):
        dim = self.basis_proj.weight.shape[1]
        self.map_weight = mx.zeros((count, dim, self.out_dim))
        self.map_bias = mx.zeros((count, self.out_dim))
        self.map_times = mx.zeros((count, 2))
        self.pop("basis_proj")

    def _maps(self, intervals):
        if "basis_proj" in self:
            return self._contract(intervals)
        known = [tuple(pair) for pair in self.map_times.tolist()]
        index = mx.array([known.index(tuple(pair)) for pair in intervals])
        return self.map_weight[index], self.map_bias[index]

    def __call__(self, hidden, intervals):
        weight, bias = self._maps(intervals)
        return hidden.astype(mx.float32) @ weight + bias[:, None]


class Head(nn.Module):
    def __init__(self, ops, dim, out_dim, num_basis, shift):
        super().__init__()
        self.ops = ops
        self.head = IntervalHead(dim, out_dim, num_basis, shift)
        self.modulation = mx.zeros((1, 2, dim))

    def __call__(self, x, embedding, intervals):
        shift, scale = (self.modulation + embedding[:, None]).transpose(1, 0, 2)
        y = self.ops.adaln(x, shift, scale)
        return self.head(y.reshape(len(intervals), -1, y.shape[-1]), intervals)


class RendererTransformer(nn.Module):
    def __init__(
        self,
        ops,
        dim=3072,
        ffn_dim=14336,
        num_heads=24,
        num_layers=30,
        latent_dim=48,
        text_dim=4096,
        text_tokens=512,
        time_dim=256,
        eps=1e-6,
        latent_size=(44, 80),
        num_basis=128,
        shift=5.0,
    ):
        super().__init__()
        self.ops = ops
        self.dim, self.num_heads = dim, num_heads
        self.latent_dim, self.text_tokens, self.time_dim = latent_dim, text_tokens, time_dim
        self.latent_size = tuple(latent_size)
        self.grid = (latent_size[0] // 2, latent_size[1] // 2)
        self.frame_tokens = self.grid[0] * self.grid[1]
        self.patch_embedding = nn.Linear(4 * latent_dim, dim)
        self.text_embedding = [nn.Linear(text_dim, dim), nn.GELU(), nn.Linear(dim, dim)]
        self.time_embedding = [nn.Linear(time_dim, dim), nn.SiLU(), nn.Linear(dim, dim)]
        self.time_projection = [nn.SiLU(), nn.Linear(dim, dim * 6)]
        self.role_embedding = nn.Embedding(6, dim)
        self.no_reference = mx.zeros((1, *self.latent_size, latent_dim))
        self.no_structure = mx.zeros((1, *self.latent_size, latent_dim))
        self.blocks = [Block(ops, dim, ffn_dim, num_heads) for _ in range(num_layers)]
        self.head = Head(ops, dim, latent_dim * 4, num_basis, shift)
        self.rotary = RotaryEmbedding(dim // num_heads, *self.grid)
        self._known_times = {}

    @property
    def dtype(self):
        return self.role_embedding.weight.dtype

    def patchify(self, latent, role):
        f, h, w, c = latent.shape
        x = latent.astype(self.dtype).reshape(f, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 5, 2, 4)
        return self.patch_embedding(x.reshape(1, -1, 4 * c)) + self.role_embedding.weight[role]

    def unpatchify(self, x):
        x = x.reshape(-1, *self.grid, 2, 2, self.latent_dim)
        return x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, *self.latent_size, self.latent_dim)

    def _time(self, value):
        key = str(value)
        if key not in self._known_times:
            x = mx.array(sinusoidal_embedding(self.time_dim, [value])).astype(self.dtype)
            x = self.time_embedding[2](nn.silu(self.time_embedding[0](x)))
            self._known_times[key] = (self.time_projection[1](nn.silu(x)).reshape(6, self.dim), x[0])
            mx.eval(self._known_times[key])
        return self._known_times[key]

    def embed_time(self, times):
        modulation, embedding = zip(*[self._time(value) for value in times], strict=True)
        return mx.stack(modulation), mx.stack(embedding)

    def embed_text(self, text):
        text = mx.pad(text.astype(self.dtype), [(0, self.text_tokens - len(text)), (0, 0)])[None]
        x = self.text_embedding[2](nn.gelu_approx(self.text_embedding[0](text)))
        out = []
        for block in self.blocks:
            keys, values = block.cross_attn.keys_values(x)
            out.append(((keys, None), (values, None), [(0, self.text_tokens)]))
        mx.eval([(k[0], v[0]) for k, v, _ in out])
        return out

    def __call__(self, tokens, modulation, positions, text, memory, keys_only=False):
        rotation = self.rotary.frames(positions)
        last = len(self.blocks) - 1
        for layer, block in enumerate(self.blocks):
            final = keys_only and layer == last
            tokens, stored = block(tokens, modulation, rotation, text[layer], memory, layer, final)
            mx.async_eval(stored if tokens is None else [tokens, *stored])
        if keys_only:
            mx.eval(stored)
        return tokens

    def velocity(self, hidden, embedding, intervals):
        return self.unpatchify(self.head(hidden, embedding, intervals))

import math

import mlx.core as mx
import mlx.nn as nn

from .rotary import rotate


class TransposedLinear(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight_t = weight
        self.bias = bias

    @classmethod
    def from_linear(cls, linear):
        return cls(mx.contiguous(linear.weight.T), linear.bias)

    def __call__(self, x):
        return x @ self.weight_t + self.bias


def per_frame(x, frames):
    return x.reshape(frames, -1, x.shape[-1])


def dequantize_rows(values, scales, dtype):
    return values.astype(dtype) * scales


class MlxOps:
    name = "mlx"

    def __init__(self, eps=1e-6):
        self.eps = eps

    def prepare(self, transformer):
        return transformer

    def _norm(self, x):
        return mx.fast.layer_norm(x, None, None, self.eps)

    def adaln(self, x, shift, scale):
        y = per_frame(self._norm(x), len(shift))
        return (y * (1 + scale[:, None]) + shift[:, None]).reshape(x.shape)

    def gated_add(self, x, y, gate):
        return x + (per_frame(y, len(gate)) * gate[:, None]).reshape(x.shape)

    def gated_add_norm(self, x, y, gate, weight, bias):
        x = self.gated_add(x, y, gate)
        return x, mx.fast.layer_norm(x, weight, bias, self.eps)

    def add_adaln(self, x, y, shift, scale):
        x = x + y
        return x, self.adaln(x, shift, scale)

    def split_heads(self, x, heads):
        return x.reshape(1, x.shape[1], heads, -1).transpose(0, 2, 1, 3)

    def rms_heads(self, x, weight, heads, rotation=None):
        x = self.split_heads(mx.fast.rms_norm(x, weight, self.eps), heads)
        return x if rotation is None else rotate(x, *rotation)

    def linear(self, layer, x):
        return layer(x)

    def linear_heads(self, layer, x, heads):
        return self.split_heads(self.linear(layer, x), heads)

    def feed_forward(self, x, up, down, hidden, gate):
        return self.gated_add(x, self.linear(down, nn.gelu_approx(self.linear(up, hidden))), gate)

    def _gather(self, store, ranges, dtype):
        values, scales = store
        parts = []
        for start, length in ranges:
            part = values[:, :, start : start + length]
            if scales is not None:
                part = dequantize_rows(part, scales[:, :, start : start + length], dtype)
            parts.append(part)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)

    def attention(self, query, keys, values, ranges):
        keys = self._gather(keys, ranges, query.dtype)
        values = self._gather(values, ranges, query.dtype)
        out = mx.fast.scaled_dot_product_attention(query, keys, values, scale=1 / math.sqrt(query.shape[-1]))
        return out.transpose(0, 2, 1, 3).reshape(1, query.shape[2], -1)

    def edge_pad(self, x, width):
        return mx.pad(x, [(0, 0), (width, width), (width, width), (0, 0)], mode="edge")

    def edge_pad_silu(self, x, width):
        return self.edge_pad(nn.silu(x), width)

    def _double(self, x, axis):
        n = x.shape[axis]
        index = mx.arange(n)
        before = mx.take(x, mx.maximum(index - 1, 0), axis=axis)
        after = mx.take(x, mx.minimum(index + 1, n - 1), axis=axis)
        pair = mx.stack([0.75 * x + 0.25 * before, 0.75 * x + 0.25 * after], axis=axis + 1)
        return pair.flatten(axis, axis + 1)

    def upsample_edge_pad(self, x):
        return self.edge_pad(self._double(self._double(x, 1), 2), 1)

    def warp(self, x, flow):
        n, h, w, c = x.shape
        column = mx.clip(mx.arange(w)[None, None, :] + flow[..., 0], 0, w - 1)
        row = mx.clip(mx.arange(h)[None, :, None] + flow[..., 1], 0, h - 1)
        left, top = mx.floor(column), mx.floor(row)
        fx, fy = (column - left)[..., None], (row - top)[..., None]
        x0, y0 = left.astype(mx.int32), top.astype(mx.int32)
        x1, y1 = mx.minimum(x0 + 1, w - 1), mx.minimum(y0 + 1, h - 1)
        flat = x.reshape(n * h * w, c).astype(mx.float32)
        base = mx.arange(n)[:, None, None] * (h * w)

        def pick(r, k):
            return flat[base + r * w + k]

        upper = pick(y0, x0) * (1 - fx) + pick(y0, x1) * fx
        lower = pick(y1, x0) * (1 - fx) + pick(y1, x1) * fx
        return (upper * (1 - fy) + lower * fy).astype(x.dtype)

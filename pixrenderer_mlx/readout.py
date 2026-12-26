import mlx.core as mx
import mlx.nn as nn


class EdgeConv(nn.Module):
    def __init__(self, ops, dim, out_dim, dilation=1):
        super().__init__()
        self.ops = ops
        self.dilation = dilation
        self.weight = mx.zeros((out_dim, 3, 3, dim))
        self.bias = mx.zeros((out_dim,))

    def convolve(self, padded):
        return mx.conv2d(padded, self.weight, dilation=self.dilation) + self.bias

    def __call__(self, x):
        return self.convolve(self.ops.edge_pad(x, self.dilation))

    def after_silu(self, x):
        return self.convolve(self.ops.edge_pad_silu(x, self.dilation))

    def after_upsample(self, x):
        return self.convolve(self.ops.upsample_edge_pad(x))


class ResidualBlock(nn.Module):
    def __init__(self, ops, dim, dilation=1):
        super().__init__()
        self.layers = [EdgeConv(ops, dim, dim, dilation), nn.SiLU(), EdgeConv(ops, dim, dim)]

    def __call__(self, x):
        return x + 0.25 * self.layers[2].after_silu(self.layers[0](x))


def _stage(ops, dim, out_dim):
    return [EdgeConv(ops, dim, out_dim), *[ResidualBlock(ops, out_dim) for _ in range(3)]]


def _run(layers, x):
    for layer in layers:
        x = layer(x)
    return x


class PixelReadout(nn.Module):
    def __init__(self, ops, dim=3072, patch_dim=32, grid_dim=96, half_dim=64, side=8):
        super().__init__()
        self.ops = ops
        self.patch_dim, self.side = patch_dim, side
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.project = nn.Linear(dim, 4 * side * side * patch_dim)
        self.encode = [
            EdgeConv(ops, patch_dim, grid_dim),
            ResidualBlock(ops, grid_dim),
            ResidualBlock(ops, grid_dim),
            ResidualBlock(ops, grid_dim, 2),
        ]
        self.motion = [
            EdgeConv(ops, grid_dim * 2, grid_dim // 2),
            nn.SiLU(),
            EdgeConv(ops, grid_dim // 2, grid_dim // 2, 2),
            nn.SiLU(),
            EdgeConv(ops, grid_dim // 2, 3),
        ]
        self.align = EdgeConv(ops, grid_dim, grid_dim)
        self.mix = [ResidualBlock(ops, grid_dim) for _ in range(3)]
        self.half_grid = _stage(ops, grid_dim, half_dim)
        self.native = _stage(ops, half_dim, patch_dim)
        self.rgb = EdgeConv(ops, patch_dim, 3)

    def _patches(self, tokens):
        t, h, w, _ = tokens.shape
        s = self.side
        normed = self.norm(tokens.astype(mx.float32)).astype(self.rgb.weight.dtype)
        x = self.project(normed).reshape(t, h, w, 4, self.patch_dim, s, s)
        return x.transpose(0, 3, 1, 5, 2, 6, 4).reshape(4 * t, s * h, s * w, self.patch_dim)

    def _motion(self, x):
        x = self.motion[2].after_silu(self.motion[0](x))
        return self.motion[4].after_silu(x).astype(mx.float32)

    def _upsample(self, x):
        x = _run(self.half_grid[1:], self.half_grid[0].after_upsample(x))
        x = _run(self.native[1:], self.native[0].after_upsample(x))
        return self.rgb(x).astype(mx.float32)

    def __call__(self, tokens, previous=None):
        x = self._patches(tokens)
        if previous is None:
            x = x[3:]
        current = _run(self.encode, x)
        before = current[:1] if previous is None else previous
        old = mx.concatenate([before, current[:-1]], axis=0)
        motion = self._motion(mx.concatenate([current, old], axis=-1))
        update = self.align(self.ops.warp(old, 24 * mx.tanh(motion[..., :2] / 24)) - current)
        gate = mx.sigmoid(motion[..., 2:])
        if previous is None:
            gate = gate * (mx.arange(len(x)) > 0)[:, None, None, None]
        x = _run(self.mix, current + gate.astype(update.dtype) * update)
        return mx.concatenate([self._upsample(x[i : i + 1]) for i in range(len(x))]), current[-1:]

    def decode(self, tokens, previous=None):
        frames = []
        for i in range(len(tokens)):
            video, previous = self(tokens[i : i + 1], previous)
            mx.async_eval(video, previous)
            frames.append(video)
        return mx.concatenate(frames), previous

import mlx.core as mx
import mlx.nn as nn


class ChannelNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class ChunkCache:
    def __init__(self, slots=None):
        self.previous = slots
        self.slots = []

    @property
    def first(self):
        return self.previous is None

    def extend(self, x, keep):
        if self.first:
            x = mx.concatenate([x[:1], x[:1], x], axis=0)
        else:
            x = mx.concatenate([self.previous[len(self.slots)], x], axis=0)
        self.slots.append(x[-keep:])
        return x


class DepthwiseTime(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = mx.zeros((3, dim))
        self.bias = mx.zeros((dim,))

    def __call__(self, x):
        return x[:-2] * self.weight[0] + x[1:-1] * self.weight[1] + x[2:] * self.weight[2] + self.bias


class TemporalMix(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw_time = DepthwiseTime(dim)
        self.pw = nn.Linear(dim, dim)

    def __call__(self, x, cache):
        return self.pw(nn.silu(self.dw_time(cache.extend(x, 2))))


class Downsample(nn.Module):
    def __init__(self, dim, out_dim, shortcut):
        super().__init__()
        self.shortcut = shortcut
        self.out_dim = out_dim
        self.spatial_conv = nn.Conv2d(dim, out_dim, 3, stride=2)
        self.time_conv = nn.Linear(3 * out_dim, out_dim)

    def _average(self, x):
        t, h, w, c = x.shape
        x = (0.5 * (x[0::2] + x[1::2])).reshape(t // 2, h // 2, 2, w // 2, 2, c)
        return x.transpose(0, 1, 3, 5, 2, 4).reshape(t // 2, h // 2, w // 2, self.out_dim, -1).mean(axis=-1)

    def __call__(self, x, cache):
        y = self.spatial_conv(mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]))
        y = cache.extend(y, 1)
        y = self.time_conv(mx.concatenate([y[:-2:2], y[1:-1:2], y[2::2]], axis=-1))
        if not self.shortcut:
            return y
        return y + self._average(mx.concatenate([x[:1], x], axis=0) if cache.first else x)


class SpatialBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = ChannelNorm(dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)

    def __call__(self, x):
        return x + self.conv2(nn.silu(self.norm2(self.conv1(nn.silu(self.norm1(x))))))


class CausalBlock(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.spatial1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = ChannelNorm(dim)
        self.spatial2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.time_mix = TemporalMix(dim)
        self.film = nn.Linear(cond_dim, dim * 2)

    def __call__(self, x, embedding, cache):
        scale, shift = mx.split(self.film(embedding), 2, axis=-1)
        y = self.spatial1(nn.silu(self.norm1(x) * (1.0 + scale) + shift))
        y = self.spatial2(nn.silu(self.norm2(y)))
        return x + self.time_mix(y, cache)


def pixel_unshuffle(x, factor=4):
    t, h, w, c = x.shape
    x = x.reshape(t, h // factor, factor, w // factor, factor, c)
    return x.transpose(0, 1, 3, 5, 2, 4).reshape(t, h // factor, w // factor, c * factor**2)


class PixelEncoder(nn.Module):
    def __init__(self, dims, shortcut, cond_dim=64):
        super().__init__()
        c0, c1, c2 = dims
        self.mode_emb = mx.zeros((1, cond_dim))
        self.stem_in = nn.Conv2d(48, c0, 3, padding=1)
        self.stage0 = [SpatialBlock(c0) for _ in range(2)]
        self.down1 = Downsample(c0, c1, shortcut)
        self.stage1 = [CausalBlock(c1, cond_dim) for _ in range(2)]
        self.down2 = Downsample(c1, c2, shortcut)
        self.stage2 = [CausalBlock(c2, cond_dim) for _ in range(3)]
        self.out_norm = ChannelNorm(c2)

    def trunk(self, pixels, cache):
        x = self.stem_in(pixel_unshuffle(pixels.astype(self.stem_in.weight.dtype)))
        for block in self.stage0:
            x = block(x)
        x = self.down1(x, cache)
        for block in self.stage1:
            x = block(x, self.mode_emb, cache)
        x = self.down2(x, cache)
        for block in self.stage2:
            x = block(x, self.mode_emb, cache)
        return nn.silu(self.out_norm(x))


class StructureEncoder(PixelEncoder):
    def __init__(self, dims=(64, 128, 256)):
        super().__init__(dims, shortcut=True)
        self.head_time = TemporalMix(dims[-1])
        self.head_ctrl = nn.Conv2d(dims[-1], 48, 3, padding=1)

    def __call__(self, pixels, slots=None):
        cache = ChunkCache(slots)
        x = self.head_time(self.trunk(pixels, cache), cache)
        return mx.clip(self.head_ctrl(x), -8.0, 8.0), cache.slots


class AppearanceEncoder(PixelEncoder):
    def __init__(self, dims=(96, 192, 384)):
        super().__init__(dims, shortcut=False)
        self.head_ref = nn.Conv2d(dims[-1], 48, 3, padding=1)

    def __call__(self, pixels):
        return self.head_ref(self.trunk(pixels, ChunkCache()))

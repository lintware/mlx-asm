import math
import mlx.core as mx
import mlx.nn as nn

from .metal_kernels import vae_rmsnorm_metal, vae_rmsnorm_silu_metal

CACHE_T = 2

VAE_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075,
    -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632,
    -0.1922, -0.9497, 0.2503, -0.2921,
]
VAE_STD = [
    2.8184, 1.4541, 2.3275, 2.6558,
    1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
]


class CausalConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding, padding)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.time_pad = 2 * padding[0]
        self.h_pad = padding[1]
        self.w_pad = padding[2]
        self.weight = mx.zeros((out_channels, kernel_size[0], kernel_size[1], kernel_size[2], in_channels))
        self.bias = mx.zeros((out_channels,))
        self._w2d = None

    def __call__(self, x, cache_x=None):
        t_pad_left = self.time_pad
        if cache_x is not None and t_pad_left > 0:
            x = mx.concatenate([cache_x, x], axis=1)
            t_pad_left -= cache_x.shape[1]
        if t_pad_left > 0:
            x = mx.pad(
                x,
                [
                    (0, 0),
                    (t_pad_left, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ],
            )
        if self.kernel_size == (3, 3, 3) and self.stride == (1, 1, 1) and self.in_channels >= 192 and x.shape[0] == 1:
            if self._w2d is None:
                self._w2d = (
                    mx.contiguous(self.weight[:, 0]),
                    mx.contiguous(self.weight[:, 1]),
                    mx.contiguous(self.weight[:, 2]),
                )
                mx.eval(self._w2d)
            t_out = x.shape[1] - 2
            x0 = x[0]
            pad2 = (self.h_pad, self.w_pad)
            w0, w1, w2 = self._w2d
            y = (
                mx.conv2d(x0[0:t_out], w0, padding=pad2)
                + mx.conv2d(x0[1 : t_out + 1], w1, padding=pad2)
                + mx.conv2d(x0[2 : t_out + 2], w2, padding=pad2)
            )
            return y[None] + self.bias
        y = mx.conv3d(x, self.weight, stride=self.stride, padding=(0, self.h_pad, self.w_pad))
        return y + self.bias


class Conv2dNHWC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        self.stride = stride
        self.padding = padding
        self.weight = mx.zeros((out_channels, kernel_size[0], kernel_size[1], in_channels))
        self.bias = mx.zeros((out_channels,))

    def __call__(self, x):
        y = mx.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        return y + self.bias


class VAERMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = math.sqrt(dim)
        self.gamma = mx.ones((dim,))

    def __call__(self, x, use_metal=True, fuse_silu=False):
        if use_metal:
            if fuse_silu:
                return vae_rmsnorm_silu_metal(x, self.gamma)
            return vae_rmsnorm_metal(x, self.gamma)
        xf = x.astype(mx.float32)
        norm = mx.sqrt(mx.maximum(mx.sum(xf * xf, axis=-1, keepdims=True), 1e-24))
        out = (xf / norm) * self.scale * self.gamma.astype(mx.float32)
        if fuse_silu:
            out = nn.silu(out)
        return out.astype(x.dtype)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.dim = dim
        self.mode = mode
        self._sub_weights = None
        if mode in ("upsample2d", "upsample3d"):
            self.conv = Conv2dNHWC(dim, dim // 2, 3, padding=1)
        elif mode in ("downsample2d", "downsample3d"):
            self.conv = Conv2dNHWC(dim, dim, 3, stride=(2, 2), padding=0)
        else:
            self.conv = None
        if mode == "upsample3d":
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample3d":
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.time_conv = None

    def _upsample_conv2d(self, x2d):
        if self._sub_weights is None:
            w_dt = self.conv.weight.dtype
            w = self.conv.weight.astype(mx.float32)
            w00 = mx.stack(
                [
                    mx.stack([w[:, 0, 0, :], w[:, 0, 1, :] + w[:, 0, 2, :]], axis=1),
                    mx.stack(
                        [
                            w[:, 1, 0, :] + w[:, 2, 0, :],
                            w[:, 1, 1, :] + w[:, 1, 2, :] + w[:, 2, 1, :] + w[:, 2, 2, :],
                        ],
                        axis=1,
                    ),
                ],
                axis=1,
            ).astype(w_dt)
            w01 = mx.stack(
                [
                    mx.stack([w[:, 0, 0, :] + w[:, 0, 1, :], w[:, 0, 2, :]], axis=1),
                    mx.stack(
                        [
                            w[:, 1, 0, :] + w[:, 1, 1, :] + w[:, 2, 0, :] + w[:, 2, 1, :],
                            w[:, 1, 2, :] + w[:, 2, 2, :],
                        ],
                        axis=1,
                    ),
                ],
                axis=1,
            ).astype(w_dt)
            w10 = mx.stack(
                [
                    mx.stack(
                        [
                            w[:, 0, 0, :] + w[:, 1, 0, :],
                            w[:, 0, 1, :] + w[:, 0, 2, :] + w[:, 1, 1, :] + w[:, 1, 2, :],
                        ],
                        axis=1,
                    ),
                    mx.stack([w[:, 2, 0, :], w[:, 2, 1, :] + w[:, 2, 2, :]], axis=1),
                ],
                axis=1,
            ).astype(w_dt)
            w11 = mx.stack(
                [
                    mx.stack(
                        [
                            w[:, 0, 0, :] + w[:, 0, 1, :] + w[:, 1, 0, :] + w[:, 1, 1, :],
                            w[:, 0, 2, :] + w[:, 1, 2, :],
                        ],
                        axis=1,
                    ),
                    mx.stack([w[:, 2, 0, :] + w[:, 2, 1, :], w[:, 2, 2, :]], axis=1),
                ],
                axis=1,
            ).astype(w_dt)
            mx.eval(w00, w01, w10, w11)
            self._sub_weights = (w00, w01, w10, w11)
        w00, w01, w10, w11 = self._sub_weights
        b = self.conv.bias
        xp = mx.pad(x2d, [(0, 0), (1, 1), (1, 1), (0, 0)])
        y00 = mx.conv2d(xp[:, :-1, :-1, :], w00, padding=(0, 0)) + b
        y01 = mx.conv2d(xp[:, :-1, 1:, :], w01, padding=(0, 0)) + b
        y10 = mx.conv2d(xp[:, 1:, :-1, :], w10, padding=(0, 0)) + b
        y11 = mx.conv2d(xp[:, 1:, 1:, :], w11, padding=(0, 0)) + b
        bt, h, w_sp, cout = y00.shape
        r0 = mx.stack([y00, y01], axis=3)
        r1 = mx.stack([y10, y11], axis=3)
        return mx.stack([r0, r1], axis=2).reshape(bt, h * 2, w_sp * 2, cout)

    def __call__(self, x, feat_cache=None, feat_idx=None, use_metal=True):
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] != "Rep":
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                elif cache_x.shape[1] < 2 and feat_cache[idx] == "Rep":
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, t, h, w, 2, c)
                x = x.transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        t = x.shape[1]
        x2d = x.reshape(b * t, h, w, c)
        if self.mode in ("upsample2d", "upsample3d"):
            x2d = self._upsample_conv2d(x2d)
        elif self.mode in ("downsample2d", "downsample3d"):
            x2d = mx.pad(x2d, [(0, 0), (0, 1), (0, 1), (0, 0)])
            x2d = self.conv(x2d)
        x = x2d.reshape(b, t, x2d.shape[1], x2d.shape[2], x2d.shape[3])

        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, -1:, :, :, :]
                x = self.time_conv(mx.concatenate([feat_cache[idx][:, -1:, :, :, :], x], axis=1))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm1 = VAERMSNorm(in_dim)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = VAERMSNorm(out_dim)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def _run_conv(self, conv, x, feat_cache, feat_idx):
        if feat_cache is None:
            return conv(x)
        idx = feat_idx[0]
        cache_x = x[:, -CACHE_T:, :, :, :]
        if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
            cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
        out = conv(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
        return out

    def __call__(self, x, feat_cache=None, feat_idx=None, use_metal=True):
        h = self.shortcut(x) if self.shortcut is not None else x
        x = self.norm1(x, use_metal=use_metal, fuse_silu=True)
        x = self._run_conv(self.conv1, x, feat_cache, feat_idx)
        x = self.norm2(x, use_metal=use_metal, fuse_silu=True)
        x = self._run_conv(self.conv2, x, feat_cache, feat_idx)
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = VAERMSNorm(dim)
        self.to_qkv = Conv2dNHWC(dim, dim * 3, 1)
        self.proj = Conv2dNHWC(dim, dim, 1)

    def __call__(self, x, feat_cache=None, feat_idx=None, use_metal=True):
        identity = x
        b, t, h, w, c = x.shape
        x2d = x.reshape(b * t, h, w, c)
        x2d = self.norm(x2d, use_metal=use_metal, fuse_silu=False)
        qkv = self.to_qkv(x2d).reshape(b * t, h * w, 3, c)
        q = qkv[:, :, 0, :].reshape(b * t, 1, h * w, c)
        k = qkv[:, :, 1, :].reshape(b * t, 1, h * w, c)
        v = qkv[:, :, 2, :].reshape(b * t, 1, h * w, c)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(c))
        out = out.reshape(b * t, h, w, c)
        out = self.proj(out).reshape(b, t, h, w, c)
        return out + identity


def _run_cached_conv3d(conv, x, feat_cache, feat_idx):
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, -CACHE_T:, :, :, :]
    if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
        cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
    out = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return out


class Encoder3d(nn.Module):
    def __init__(self, dim=96, z_dim=32, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temperal_downsample=(False, True, True)):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                downsamples.append(Resample(out_dim, mode=mode))
        self.downsamples = downsamples
        self.middle = [
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        ]
        self.head_norm = VAERMSNorm(out_dim)
        self.head_conv = CausalConv3d(out_dim, z_dim, 3, padding=1)
        self.num_cache_slots = self._count_slots()

    def _count_slots(self):
        n = 1
        for layer in self.downsamples:
            if isinstance(layer, ResidualBlock):
                n += 2
            elif isinstance(layer, Resample) and layer.mode == "downsample3d":
                n += 1
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                n += 2
        n += 1
        return n

    def __call__(self, x, feat_cache=None, feat_idx=None, use_metal=True):
        x = _run_cached_conv3d(self.conv1, x, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx, use_metal=use_metal)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx, use_metal=use_metal)
        x = self.head_norm(x, use_metal=use_metal, fuse_silu=True)
        x = _run_cached_conv3d(self.head_conv, x, feat_cache, feat_idx)
        return x


class Decoder3d(nn.Module):
    def __init__(self, dim=96, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temperal_upsample=(True, True, False)):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = [
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        ]
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i in (1, 2, 3):
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                upsamples.append(Resample(out_dim, mode=mode))
        self.upsamples = upsamples
        self.head_norm = VAERMSNorm(out_dim)
        self.head_conv = CausalConv3d(out_dim, 3, 3, padding=1)
        self.num_cache_slots = self._count_slots()

    def _count_slots(self):
        n = 1
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                n += 2
        for layer in self.upsamples:
            if isinstance(layer, ResidualBlock):
                n += 2
            elif isinstance(layer, Resample) and layer.mode == "upsample3d":
                n += 1
        n += 1
        return n

    def __call__(self, x, feat_cache=None, feat_idx=None, use_metal=True):
        x = _run_cached_conv3d(self.conv1, x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx, use_metal=use_metal)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, use_metal=use_metal)
        x = self.head_norm(x, use_metal=use_metal, fuse_silu=True)
        x = _run_cached_conv3d(self.head_conv, x, feat_cache, feat_idx)
        return x


class WanVAE(nn.Module):
    def __init__(self, z_dim=16, dtype=mx.bfloat16, use_metal=True):
        super().__init__()
        self.z_dim = z_dim
        self.dtype = dtype
        self.use_metal = use_metal
        self.encoder = Encoder3d(dim=96, z_dim=z_dim * 2, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temperal_downsample=(False, True, True))
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim=96, z_dim=z_dim, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temperal_upsample=(True, True, False))
        self._mean = mx.array(VAE_MEAN, dtype=dtype).reshape(1, 1, 1, 1, z_dim)
        self._inv_std = (1.0 / mx.array(VAE_STD, dtype=mx.float32)).astype(dtype).reshape(1, 1, 1, 1, z_dim)
        self.clear_cache()

    def clear_encode_cache(self):
        self._enc_feat_map = [None] * self.encoder.num_cache_slots

    def clear_decode_cache(self):
        self._dec_feat_map = [None] * self.decoder.num_cache_slots

    def clear_cache(self):
        self.clear_encode_cache()
        self.clear_decode_cache()

    def encode_single(self, x_ndhwc):
        self.clear_encode_cache()
        feat_idx = [0]
        h = self.encoder(x_ndhwc, feat_cache=self._enc_feat_map, feat_idx=feat_idx, use_metal=self.use_metal)
        mu, _ = mx.split(self.conv1(h), 2, axis=-1)
        mu = (mu - self._mean) * self._inv_std
        self.clear_encode_cache()
        return mu

    def encode_stream_chunk(self, x_ndhwc):
        feat_idx = [0]
        h = self.encoder(x_ndhwc, feat_cache=self._enc_feat_map, feat_idx=feat_idx, use_metal=self.use_metal)
        mu, _ = mx.split(self.conv1(h), 2, axis=-1)
        mu = (mu - self._mean) * self._inv_std
        return mu

    def decode_stream_chunk(self, z_ndhwc):
        z = z_ndhwc / self._inv_std + self._mean
        x = self.conv2(z)
        outs = []
        for t in range(x.shape[1]):
            feat_idx = [0]
            dec = self.decoder(x[:, t : t + 1, :, :, :], feat_cache=self._dec_feat_map, feat_idx=feat_idx, use_metal=self.use_metal)
            outs.append(dec)
        out = mx.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
        return mx.clip(out, -1.0, 1.0)

    def load_pytorch_weights(self, path):
        import torch

        sd = torch.load(path, map_location="cpu", weights_only=True)
        mapped = {}
        for k, v in sd.items():
            arr = v.float().numpy()
            if arr.ndim == 5:
                arr = arr.transpose(0, 2, 3, 4, 1)
            elif arr.ndim == 4:
                if k.endswith(".gamma"):
                    arr = arr.reshape(-1)
                else:
                    arr = arr.transpose(0, 2, 3, 1)
            elif arr.ndim == 3 and k.endswith(".gamma"):
                arr = arr.reshape(-1)
            nk = self._remap_key(k)
            mapped[nk] = mx.array(arr).astype(self.dtype)
        self.load_weights(list(mapped.items()), strict=True)
        return self

    def load_mlx_weights(self, path):
        raw = mx.load(path)
        mapped = {k: (v.astype(self.dtype) if v.dtype != self.dtype else v) for k, v in raw.items()}
        self.load_weights(list(mapped.items()), strict=True)
        return self

    @staticmethod
    def _remap_key(k):
        k = k.replace(".residual.0.gamma", ".norm1.gamma")
        k = k.replace(".residual.2.", ".conv1.")
        k = k.replace(".residual.3.gamma", ".norm2.gamma")
        k = k.replace(".residual.6.", ".conv2.")
        k = k.replace(".resample.1.", ".conv.")
        k = k.replace(".head.0.gamma", ".head_norm.gamma")
        k = k.replace(".head.2.", ".head_conv.")
        return k

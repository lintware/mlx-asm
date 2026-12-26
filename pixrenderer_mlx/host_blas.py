import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F

from . import text_encoder
from .ops import MlxOps


def to_torch(x):
    return torch.from_numpy(np.array(x.astype(mx.float32), copy=False))


def to_mlx(x, dtype):
    return mx.array(x.contiguous().numpy()).astype(dtype)


def linear(layer, x):
    weight = to_torch(layer.weight)
    return to_mlx(F.linear(to_torch(x), weight, to_torch(layer.bias)), x.dtype)


def project(x, weight):
    return to_mlx(to_torch(x) @ to_torch(weight).T, x.dtype)


def gelu(x):
    return to_mlx(F.gelu(to_torch(x), approximate="tanh"), x.dtype)


def conv2d(x, weight, stride=1, padding=0, dilation=1, groups=1, **_):
    out = F.conv2d(
        to_torch(x).permute(0, 3, 1, 2), to_torch(weight).permute(0, 3, 1, 2), None, stride, padding, dilation, groups
    )
    return to_mlx(out.permute(0, 2, 3, 1), x.dtype)


class HostOps(MlxOps):
    name = "host"

    def attention(self, query, keys, values, ranges):
        keys, values = self._gather(keys, ranges, query.dtype), self._gather(values, ranges, query.dtype)
        with torch.inference_mode():
            out = F.scaled_dot_product_attention(*(to_torch(x) for x in (query, keys, values)))
        return to_mlx(out.transpose(1, 2).flatten(2), query.dtype)


def install(threads=12):
    torch.set_num_threads(threads)
    nn.Linear.__call__ = linear
    nn.gelu_approx = gelu
    mx.conv2d = conv2d
    text_encoder.project = project
    return HostOps()

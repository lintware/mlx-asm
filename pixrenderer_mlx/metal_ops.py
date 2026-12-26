import mlx.core as mx
import mlx.nn as nn

from . import kernels as k
from .ops import MlxOps, TransposedLinear

MIN_ROWS = 256
MIN_RANGE_VALUES = 8


def has_neural_accelerators():
    architecture = mx.device_info().get("architecture", "")
    digits = "".join(c for c in architecture if c.isdigit())
    return bool(digits) and int(digits) >= 17


class MetalOps(MlxOps):
    name = "metal"

    def __init__(self, eps=1e-6, fused_gemm=True, fused_attention=True):
        super().__init__(eps)
        self.fused_gemm, self.fused_attention = fused_gemm, fused_attention
        self._constants = {}

    def _uints(self, *values):
        if values not in self._constants:
            self._constants[values] = mx.array(values, dtype=mx.uint32)
        return self._constants[values]

    def prepare(self, transformer):
        if transformer.dim % 1024 or transformer.dim // transformer.num_heads != 128:
            raise ValueError("the Metal kernels need a width that divides by 1024 and heads of 128 channels")
        if self.fused_gemm:
            for block in transformer.blocks:
                for owner in (block.self_attn, block.cross_attn):
                    for name in "qkvo":
                        if type(owner[name]) is nn.Linear:
                            owner[name] = TransposedLinear.from_linear(owner[name])
                for i in (0, 2):
                    if type(block.ffn[i]) is nn.Linear:
                        block.ffn[i] = TransposedLinear.from_linear(block.ffn[i])
                mx.eval(block.parameters())
        return transformer

    def _rows(self, kernel, inputs, x, outputs=1, shape=None):
        rows, dim = x.shape[1:]
        out = kernel(
            inputs,
            grid=(rows * 128, 1, 1),
            threadgroup=(128, 1, 1),
            shapes=[shape or x.shape] * outputs,
            dtypes=[mx.bfloat16] * outputs,
            template=[("D", dim)],
        )
        return out[0] if outputs == 1 else out

    def adaln(self, x, shift, scale):
        cfg = self._uints(x.shape[1] // len(shift))
        return self._rows(k.ADALN, [x, scale, shift, cfg], x)

    def gated_add_norm(self, x, y, gate, weight, bias):
        cfg = self._uints(x.shape[1] // len(gate))
        return self._rows(k.GATED_ADD_NORM, [x, y, gate, weight, bias, cfg], x, 2)

    def add_adaln(self, x, y, shift, scale):
        cfg = self._uints(x.shape[1] // len(shift))
        return self._rows(k.ADD_ADALN, [x, y, scale, shift, cfg], x, 2)

    def rms_heads(self, x, weight, heads, rotation=None):
        shape = (1, heads, x.shape[1], 128)
        if rotation is None:
            return self._rows(k.RMS_HEADS, [x, weight], x, shape=shape)
        return self._rows(k.RMS_ROPE_HEADS, [x, weight, *rotation], x, shape=shape)

    def _transposed(self, layer):
        if isinstance(layer, TransposedLinear):
            return layer.weight_t
        if not isinstance(layer, nn.QuantizedLinear) or layer.bits != 8 or layer.group_size != 64:
            return None
        n, inputs = layer.weight.shape[0], layer.weight.shape[1] * 4
        return k.DEQUANTIZE_TRANSPOSED(
            [layer.weight, layer.scales, layer.biases, self._uints(n, inputs)],
            grid=(n // 32 * 128, inputs // 64, 1),
            threadgroup=(128, 1, 1),
            shapes=[(inputs, n)],
            dtypes=[mx.bfloat16],
        )[0]

    def _gemm(self, kernel, x, layer, extra=(), frame_tokens=1, shape=None):
        if not self.fused_gemm or x.shape[1] < MIN_ROWS:
            return None
        weight = self._transposed(layer)
        if weight is None or weight.shape[0] % 64 or weight.shape[1] % 64:
            return None
        inputs, n = weight.shape
        rows = x.shape[1]
        return kernel(
            [x, weight, layer.bias, *extra, self._uints(rows, n, inputs, frame_tokens)],
            grid=(n // 64 * 128, (rows + 63) // 64, 1),
            threadgroup=(128, 1, 1),
            shapes=[shape or (1, rows, n)],
            dtypes=[mx.bfloat16],
        )[0]

    def linear(self, layer, x):
        out = self._gemm(k.LINEAR, x, layer)
        return layer(x) if out is None else out

    def linear_heads(self, layer, x, heads):
        out = self._gemm(k.LINEAR_HEADS, x, layer, shape=(1, heads, x.shape[1], 128))
        return self.split_heads(layer(x), heads) if out is None else out

    def feed_forward(self, x, up, down, hidden, gate):
        inner = self._gemm(k.LINEAR_GELU, hidden, up)
        if inner is None:
            return super().feed_forward(x, up, down, hidden, gate)
        return self._gemm(k.LINEAR_GATED_ADD, inner, down, (x, gate), x.shape[1] // len(gate))

    def attention(self, query, keys, values, ranges):
        if not self.fused_attention:
            return super().attention(query, keys, values, ranges)
        _, heads, rows, _ = query.shape
        flat = [v for pair in ranges for v in pair]
        flat = self._uints(*flat, *[0] * (MIN_RANGE_VALUES - len(flat)))
        cfg = self._uints(rows, keys[0].shape[2], len(ranges), heads)
        kernel, scales = (k.ATTENTION, []) if keys[1] is None else (k.ATTENTION_INT8, [keys[1], values[1]])
        return kernel(
            [query, keys[0], values[0], *scales, flat, cfg],
            grid=((rows + 63) // 64 * 256, heads, 1),
            threadgroup=(256, 1, 1),
            shapes=[(1, rows, heads * 128)],
            dtypes=[mx.bfloat16],
        )[0]

    def _pixels(self, kernel, inputs, shape, dtype, template=()):
        n, h, w, c = shape
        return kernel(
            inputs,
            grid=(c // 4, w, n * h),
            threadgroup=(min(8, c // 4), 8, 4),
            shapes=[shape],
            dtypes=[dtype],
            template=[("T", dtype), *template],
        )[0]

    def _edge(self, x, width, silu):
        n, h, w, c = x.shape
        shape = (n, h + 2 * width, w + 2 * width, c)
        return self._pixels(k.EDGE_PAD, [x, self._uints(h, w, c, width)], shape, x.dtype, [("SILU", silu)])

    def edge_pad(self, x, width):
        return self._edge(x, width, False)

    def edge_pad_silu(self, x, width):
        return self._edge(x, width, True)

    def upsample_edge_pad(self, x):
        n, h, w, c = x.shape
        shape = (n, 2 * h + 2, 2 * w + 2, c)
        return self._pixels(k.UPSAMPLE_EDGE_PAD, [x, self._uints(h, w, c, 1)], shape, x.dtype)

    def warp(self, x, flow):
        _, h, w, c = x.shape
        return self._pixels(k.WARP, [x, flow, self._uints(h, w, c, 0)], x.shape, x.dtype)


def make_ops(name="auto"):
    if name == "mlx" or (name == "auto" and not mx.metal.is_available()):
        return MlxOps()
    if name == "metal":
        return MetalOps()
    plain = has_neural_accelerators()
    return MetalOps(fused_gemm=not plain, fused_attention=not plain)

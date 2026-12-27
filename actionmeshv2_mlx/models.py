import json
import math
import os
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .metal_kernels import (
    metal_concat_cast,
    metal_gelu_exact,
    metal_head_rmsnorm_transpose,
    metal_layernorm_f32,
    metal_qkv_rmsnorm_rope_transpose,
    metal_qkv_rmsnorm_transpose,
    metal_res_layernorm_f32,
    metal_res_layernorm_half_bias_f32,
)
from .nodes import pack_nodes, unpack_nodes

POSITION_SCALE = 0.99


def _mlx_layernorm_f32(x, weight, bias, eps=1e-5, out_dtype=None):
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) * (xf - mean), axis=-1, keepdims=True)
    nv = (xf - mean) * mx.rsqrt(var + eps)
    out = nv * weight.astype(mx.float32) + bias.astype(mx.float32)
    target = x.dtype if out_dtype is None else out_dtype
    return out.astype(target)


def _mlx_rmsnorm_f32(x, weight, eps=1e-6):
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * weight.astype(mx.float32)).astype(x.dtype)


def _gelu_exact(x, use_metal=True):
    if use_metal:
        return metal_gelu_exact(x)
    return nn.gelu(x)


def _ln_f32(x, weight, bias, eps=1e-5, out_dtype=None, use_metal=True):
    if use_metal and x.shape[-1] <= 2048 and x.shape[-1] % 256 == 0:
        return metal_layernorm_f32(x, weight, bias, eps=eps, out_dtype=out_dtype)
    return _mlx_layernorm_f32(x, weight, bias, eps=eps, out_dtype=out_dtype)


def _res_ln_f32(x, y, weight, bias, eps=1e-5, out_dtype=None, use_metal=True):
    if use_metal and x.shape[-1] <= 2048 and x.shape[-1] % 256 == 0:
        return metal_res_layernorm_f32(x, y, weight, bias, eps=eps, out_dtype=out_dtype)
    x_out = x.astype(mx.float32) + y.astype(mx.float32)
    ln_out = _mlx_layernorm_f32(x_out, weight, bias, eps=eps, out_dtype=out_dtype)
    return x_out, ln_out


class FP32LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.bias = mx.zeros((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x, out_dtype=None, use_metal=True):
        return _ln_f32(x, self.weight, self.bias, eps=self.eps, out_dtype=out_dtype, use_metal=use_metal)


class HeadRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x):
        return _mlx_rmsnorm_f32(x, self.weight, eps=self.eps)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim, num_freqs=128, max_period=10000.0):
        super().__init__()
        idx = mx.arange(num_freqs, dtype=mx.float32)
        self._freqs = mx.exp(-math.log(max_period) * idx / float(num_freqs))
        self.linear = nn.Linear(2 * num_freqs, dim)

    def __call__(self, x):
        angles = x.astype(mx.float32)[..., None] * self._freqs
        emb = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        return self.linear(emb.astype(self.linear.weight.dtype))


class FrequencyEmbedding(nn.Module):
    def __init__(self, num_freqs=8, input_dim=3):
        super().__init__()
        self._freqs = mx.power(2.0, mx.arange(num_freqs, dtype=mx.float32))
        self.out_dim = input_dim * (2 * num_freqs + 1)

    def __call__(self, x):
        xf = x.astype(mx.float32)
        embed = (xf[..., None] * self._freqs).reshape(*xf.shape[:-1], -1)
        return mx.concatenate([xf, mx.sin(embed), mx.cos(embed)], axis=-1)


def timesteps_embedding(timesteps, dim, max_period=10000.0):
    half = dim // 2
    exponent = -math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / float(half)
    freqs = mx.exp(exponent)
    args = timesteps.astype(mx.float32)[:, None] * freqs[None, :]
    return mx.concatenate([mx.sin(args), mx.cos(args)], axis=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim, out_dim):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.linear_2 = nn.Linear(time_embed_dim, out_dim)

    def __call__(self, x, use_metal=True):
        h = self.linear_1(x)
        h = _gelu_exact(h, use_metal=use_metal)
        return self.linear_2(h)


def rope_frequencies(positions, dim, base=10000.0):
    inv_freq = 1.0 / mx.power(base, mx.arange(0, dim, 2, dtype=mx.float32) / float(dim))
    phases = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    c = mx.repeat(mx.cos(phases), 2, axis=1)
    s = mx.repeat(mx.sin(phases), 2, axis=1)
    return c, s


def apply_rope_mlx(x, cos, sin):
    c = cos[:, None, :, :].astype(mx.float32)
    s = sin[:, None, :, :].astype(mx.float32)
    xf = x.astype(mx.float32)
    xr = xf[..., 0::2]
    xi = xf[..., 1::2]
    x_rot = mx.stack([-xi, xr], axis=-1).reshape(xf.shape)
    return (xf * c + x_rot * s).astype(x.dtype)


class DiTAttention(nn.Module):
    def __init__(self, dim, num_heads, context_dim=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.context_dim = context_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.is_self = context_dim is None
        kv_in = dim if context_dim is None else context_dim
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(kv_in, dim, bias=False)
        self.to_v = nn.Linear(kv_in, dim, bias=False)
        self.qkv = None
        self.norm_q = HeadRMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = HeadRMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.Linear(dim, dim, bias=True)

    def fuse_qkv(self):
        if not self.is_self or self.qkv is not None:
            return
        w = mx.concatenate([self.to_q.weight, self.to_k.weight, self.to_v.weight], axis=0)
        lin = nn.Linear(self.dim, 3 * self.dim, bias=False)
        lin.weight = w
        self.qkv = lin
        self.to_q = None
        self.to_k = None
        self.to_v = None

    def precompute_kv(self, context, use_metal=True, compute_dtype=None):
        ctx = context if compute_dtype is None else context.astype(compute_dtype)
        b, m, _ = ctx.shape
        k_proj = self.to_k(ctx)
        v_proj = self.to_v(ctx)
        if use_metal and self.head_dim == 128:
            k = metal_head_rmsnorm_transpose(
                k_proj, self.norm_k.weight, self.num_heads, eps=self.norm_k.eps, out_dtype=k_proj.dtype
            )
        else:
            k = k_proj.reshape(b, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.norm_k(k)
        v = v_proj.reshape(b, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(
        self,
        x,
        context=None,
        rope=None,
        cached_kv=None,
        use_metal=True,
        uncond_zero_half=False,
        pack_cfg_kv=False,
        return_cond_only=False,
    ):
        b, n, _ = x.shape
        h, d = self.num_heads, self.head_dim

        if self.is_self:
            if self.qkv is not None:
                qkv = self.qkv(x)
                if use_metal and rope is not None and d == 128:
                    q, k, v = metal_qkv_rmsnorm_rope_transpose(
                        qkv,
                        self.norm_q.weight,
                        self.norm_k.weight,
                        rope[0],
                        rope[1],
                        h,
                        eps=self.norm_q.eps,
                        out_dtype=qkv.dtype,
                    )
                else:
                    q, k, v = mx.split(qkv, 3, axis=-1)
                    q = self.norm_q(q.reshape(b, n, h, d).transpose(0, 2, 1, 3))
                    k = self.norm_k(k.reshape(b, n, h, d).transpose(0, 2, 1, 3))
                    v = v.reshape(b, n, h, d).transpose(0, 2, 1, 3)
                    if rope is not None:
                        q = apply_rope_mlx(q, rope[0], rope[1])
                        k = apply_rope_mlx(k, rope[0], rope[1])
            else:
                q = self.norm_q(self.to_q(x).reshape(b, n, h, d).transpose(0, 2, 1, 3))
                k = self.norm_k(self.to_k(x).reshape(b, n, h, d).transpose(0, 2, 1, 3))
                v = self.to_v(x).reshape(b, n, h, d).transpose(0, 2, 1, 3)
                if rope is not None:
                    q = apply_rope_mlx(q, rope[0], rope[1])
                    k = apply_rope_mlx(k, rope[0], rope[1])
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            out = out.transpose(0, 2, 1, 3).reshape(b, n, self.dim)
            return self.to_out(out)

        if uncond_zero_half and cached_kv is not None:
            half_b = b // 2
            x_cond = x[half_b:]
            q_proj = self.to_q(x_cond)
            if use_metal and d == 128:
                q = metal_head_rmsnorm_transpose(
                    q_proj, self.norm_q.weight, h, eps=self.norm_q.eps, out_dtype=q_proj.dtype
                )
            else:
                q = self.norm_q(q_proj.reshape(half_b, n, h, d).transpose(0, 2, 1, 3))
            k, v = cached_kv
            out_cond = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            out_cond = self.to_out(out_cond.transpose(0, 2, 1, 3).reshape(half_b, n, self.dim))
            if return_cond_only:
                return out_cond
            out_uncond = mx.broadcast_to(
                self.to_out.bias.astype(out_cond.dtype)[None, None, :],
                (half_b, n, self.dim),
            )
            return mx.concatenate([out_uncond, out_cond], axis=0)

        if cached_kv is not None and pack_cfg_kv and cached_kv[0].shape[0] == 1 and b > 1:
            q_proj = self.to_q(x).reshape(1, b * n, self.dim)
            if use_metal and d == 128:
                q = metal_head_rmsnorm_transpose(
                    q_proj, self.norm_q.weight, h, eps=self.norm_q.eps, out_dtype=q_proj.dtype
                )
            else:
                q = self.norm_q(q_proj.reshape(1, b * n, h, d).transpose(0, 2, 1, 3))
            k, v = cached_kv
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            out = out.transpose(0, 2, 1, 3).reshape(b, n, self.dim)
            return self.to_out(out)

        q_proj = self.to_q(x)
        if use_metal and d == 128:
            q = metal_head_rmsnorm_transpose(
                q_proj, self.norm_q.weight, h, eps=self.norm_q.eps, out_dtype=q_proj.dtype
            )
        else:
            q = self.norm_q(q_proj.reshape(b, n, h, d).transpose(0, 2, 1, 3))

        if cached_kv is not None:
            k, v = cached_kv
            if k.shape[0] == 1 and b > 1:
                k = mx.broadcast_to(k, (b, h, k.shape[2], d))
                v = mx.broadcast_to(v, (b, h, v.shape[2], d))
        else:
            k, v = self.precompute_kv(context, use_metal=use_metal)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, self.dim)
        return self.to_out(out)


class DiTFeedForward(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, inner_dim)
        self.fc2 = nn.Linear(inner_dim, dim)

    def __call__(self, x, use_metal=True):
        h = self.fc1(x)
        h = _gelu_exact(h, use_metal=use_metal)
        return self.fc2(h)


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, video_dim, identity_dim, mlp_ratio=4.0, skip=False):
        super().__init__()
        self.has_skip = skip
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.skip_norm = FP32LayerNorm(dim, eps=1e-5) if skip else None
        self.norm_self = FP32LayerNorm(dim, eps=1e-5)
        self.self_attn = DiTAttention(dim, num_heads)
        self.norm_video = FP32LayerNorm(dim, eps=1e-5)
        self.video_attn = DiTAttention(dim, num_heads, context_dim=video_dim)
        self.norm_ff = FP32LayerNorm(dim, eps=1e-5)
        self.ff = DiTFeedForward(dim, int(dim * mlp_ratio))
        self.norm_identity = FP32LayerNorm(dim, eps=1e-5)
        self.identity_attn = DiTAttention(dim, num_heads, context_dim=identity_dim)

    def __call__(
        self,
        x,
        video,
        identity,
        rope_seq,
        num_frames,
        skip=None,
        compute_dtype=mx.float16,
        use_metal=True,
        cached_video_kv=None,
        cached_identity_kv=None,
        uncond_zero_half=False,
    ):
        bt, n, d = x.shape
        b = bt // num_frames
        seq_len = num_frames * n

        if self.has_skip:
            if use_metal:
                cat_in = metal_concat_cast(skip, x, compute_dtype)
            else:
                cat_in = mx.concatenate([skip, x], axis=-1).astype(compute_dtype)
            x = self.skip_norm(self.skip_linear(cat_in), out_dtype=mx.float32, use_metal=use_metal)

        h_self = self.norm_self(x, out_dtype=compute_dtype, use_metal=use_metal)
        h_self_seq = h_self.reshape(b, seq_len, d)
        attn_self = self.self_attn(h_self_seq, rope=rope_seq, use_metal=use_metal)
        attn_self = attn_self.reshape(bt, n, d)

        x, h_video = _res_ln_f32(
            x,
            attn_self,
            self.norm_video.weight,
            self.norm_video.bias,
            eps=self.norm_video.eps,
            out_dtype=compute_dtype,
            use_metal=use_metal,
        )
        if uncond_zero_half and cached_video_kv is not None and use_metal and d <= 2048 and d % 256 == 0:
            attn_video_cond = self.video_attn(
                h_video,
                context=None,
                cached_kv=cached_video_kv,
                use_metal=use_metal,
                uncond_zero_half=True,
                return_cond_only=True,
            )
            x, h_ff = metal_res_layernorm_half_bias_f32(
                x,
                attn_video_cond,
                self.video_attn.to_out.bias,
                self.norm_ff.weight,
                self.norm_ff.bias,
                eps=self.norm_ff.eps,
                out_dtype=compute_dtype,
            )
        else:
            attn_video = self.video_attn(
                h_video,
                context=None if cached_video_kv is not None else video.astype(compute_dtype),
                cached_kv=cached_video_kv,
                use_metal=use_metal,
                uncond_zero_half=uncond_zero_half,
            )
            x, h_ff = _res_ln_f32(
                x,
                attn_video,
                self.norm_ff.weight,
                self.norm_ff.bias,
                eps=self.norm_ff.eps,
                out_dtype=compute_dtype,
                use_metal=use_metal,
            )
        ff_out = self.ff(h_ff, use_metal=use_metal)

        x, h_id = _res_ln_f32(
            x,
            ff_out,
            self.norm_identity.weight,
            self.norm_identity.bias,
            eps=self.norm_identity.eps,
            out_dtype=compute_dtype,
            use_metal=use_metal,
        )
        h_id_seq = h_id.reshape(b, seq_len, d)
        attn_id = self.identity_attn(
            h_id_seq,
            context=None if cached_identity_kv is not None else identity.astype(compute_dtype),
            cached_kv=cached_identity_kv,
            use_metal=use_metal,
            pack_cfg_kv=(cached_identity_kv is not None and b > 1),
        )
        return x + attn_id.reshape(bt, n, d).astype(mx.float32)

    def forward_dedup_first(
        self,
        x0,
        rope_b1,
        num_frames,
        identity,
        compute_dtype=mx.float16,
        use_metal=True,
        cached_video_kv=None,
        cached_identity_kv=None,
    ):
        t, n, d = x0.shape
        seq_len = num_frames * n
        h_self = self.norm_self(x0, out_dtype=compute_dtype, use_metal=use_metal)
        attn_self = self.self_attn(h_self.reshape(1, seq_len, d), rope=rope_b1, use_metal=use_metal).reshape(t, n, d)
        x0, h_video0 = _res_ln_f32(
            x0,
            attn_self,
            self.norm_video.weight,
            self.norm_video.bias,
            eps=self.norm_video.eps,
            out_dtype=compute_dtype,
            use_metal=use_metal,
        )
        attn_video_cond = self.video_attn(
            h_video0,
            context=None,
            cached_kv=cached_video_kv,
            use_metal=use_metal,
            uncond_zero_half=False,
        )
        x = mx.concatenate([x0, x0], axis=0)
        if use_metal and d <= 2048 and d % 256 == 0:
            x, h_ff = metal_res_layernorm_half_bias_f32(
                x,
                attn_video_cond,
                self.video_attn.to_out.bias,
                self.norm_ff.weight,
                self.norm_ff.bias,
                eps=self.norm_ff.eps,
                out_dtype=compute_dtype,
            )
        else:
            out_uncond = mx.broadcast_to(
                self.video_attn.to_out.bias.astype(attn_video_cond.dtype)[None, None, :],
                (t, n, d),
            )
            attn_video = mx.concatenate([out_uncond, attn_video_cond], axis=0)
            x, h_ff = _res_ln_f32(
                x,
                attn_video,
                self.norm_ff.weight,
                self.norm_ff.bias,
                eps=self.norm_ff.eps,
                out_dtype=compute_dtype,
                use_metal=use_metal,
            )
        ff_out = self.ff(h_ff, use_metal=use_metal)
        x, h_id = _res_ln_f32(
            x,
            ff_out,
            self.norm_identity.weight,
            self.norm_identity.bias,
            eps=self.norm_identity.eps,
            out_dtype=compute_dtype,
            use_metal=use_metal,
        )
        h_id_seq = h_id.reshape(2, seq_len, d)
        attn_id = self.identity_attn(
            h_id_seq,
            context=None if cached_identity_kv is not None else identity.astype(compute_dtype),
            cached_kv=cached_identity_kv,
            use_metal=use_metal,
            pack_cfg_kv=(cached_identity_kv is not None),
        )
        return x + attn_id.reshape(2 * t, n, d).astype(mx.float32)


class MotionDiffusionModel(nn.Module):
    def __init__(
        self,
        node_dim=9,
        num_layers=21,
        width=2048,
        num_heads=16,
        mlp_ratio=4.0,
        video_dim=1024,
        identity_dim=64,
        representations=("mesh", "gaussians"),
    ):
        super().__init__()
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.width = width
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.video_dim = video_dim
        self.identity_dim = identity_dim
        self.representations = tuple(representations)

        self.flow_step_embedder = TimestepEmbedding(width, 4 * width, width)
        self.node_proj_in = nn.Linear(2 * node_dim, width)
        self.node_index_embedder = SinusoidalEmbedding(width)
        self.identity_maps = {
            name: nn.Linear(identity_dim, identity_dim, bias=False)
            for name in representations
        }
        self.blocks = [
            DiTBlock(
                width,
                num_heads,
                video_dim=video_dim,
                identity_dim=identity_dim,
                mlp_ratio=mlp_ratio,
                skip=layer > num_layers // 2,
            )
            for layer in range(num_layers)
        ]
        self.norm_out = FP32LayerNorm(width, eps=1e-5)
        self.node_proj_out = nn.Linear(width, node_dim)
        self._node_idx_cache = {}

    def fuse_qkv(self):
        for blk in self.blocks:
            blk.self_attn.fuse_qkv()

    def quantize_blocks(self, bits=8, group_size=64):
        def _pred(path, module):
            if not isinstance(module, nn.Linear):
                return False
            if not path.startswith("blocks."):
                return False
            in_dim = module.weight.shape[1]
            return in_dim >= 256 and in_dim % group_size == 0

        nn.quantize(self, group_size=group_size, bits=bits, class_predicate=_pred)

    def _get_node_index_emb(self, k):
        emb = self._node_idx_cache.get(k)
        if emb is None:
            emb = self.node_index_embedder(mx.arange(k, dtype=mx.float32)).astype(mx.float32)
            mx.eval(emb)
            self._node_idx_cache[k] = emb
        return emb

    def precompute_identity_kv(self, identity, representation, compute_dtype=mx.float16, use_metal=True):
        id_in = identity.astype(self.identity_maps[representation].weight.dtype)
        mapped = self.identity_maps[representation](id_in).astype(compute_dtype)
        kv_list = []
        for blk in self.blocks:
            kv_list.append(blk.identity_attn.precompute_kv(mapped, use_metal=use_metal, compute_dtype=compute_dtype))
        return kv_list

    def precompute_video_kv(self, video_features, compute_dtype=mx.float16, use_metal=True):
        vid = video_features.reshape(-1, video_features.shape[-2], video_features.shape[-1]).astype(compute_dtype)
        kv_list = []
        for blk in self.blocks:
            kv_list.append(blk.video_attn.precompute_kv(vid, use_metal=use_metal, compute_dtype=compute_dtype))
        return kv_list

    def precompute_rope(self, frame_index, k, b=2):
        t = frame_index.shape[1]
        min_idx = mx.min(frame_index[:1], axis=1, keepdims=True)
        positions = (frame_index[:1] - min_idx).reshape(-1)
        cos, sin = rope_frequencies(positions, self.head_dim)
        cos_b1 = mx.contiguous(mx.broadcast_to(cos[:, None, :], (t, k + 1, self.head_dim)).reshape(1, t * (k + 1), self.head_dim))
        sin_b1 = mx.contiguous(mx.broadcast_to(sin[:, None, :], (t, k + 1, self.head_dim)).reshape(1, t * (k + 1), self.head_dim))
        if b == 1:
            return (cos_b1, sin_b1), (cos_b1, sin_b1)
        cos_b = mx.contiguous(mx.broadcast_to(cos_b1, (b, t * (k + 1), self.head_dim)))
        sin_b = mx.contiguous(mx.broadcast_to(sin_b1, (b, t * (k + 1), self.head_dim)))
        return (cos_b1, sin_b1), (cos_b, sin_b)

    def __call__(
        self,
        nodes,
        flow_step,
        frame_index,
        video_features,
        identity,
        nodes_ref,
        representation,
        compute_dtype=mx.float16,
        use_metal=True,
        cached_video_kv=None,
        cached_identity_kv=None,
        uncond_zero_half=False,
        cached_rope=None,
        dedup_cfg_layer0=True,
    ):
        b, t, k, _ = nodes.shape
        if cached_identity_kv is None:
            id_in = identity.astype(self.identity_maps[representation].weight.dtype)
            id_mapped = self.identity_maps[representation](id_in)
        else:
            id_mapped = None

        use_dedup0 = uncond_zero_half and cached_video_kv is not None and b == 2 and dedup_cfg_layer0

        if cached_rope is not None:
            rope_b1, rope_seq = cached_rope
        else:
            min_idx = mx.min(frame_index, axis=1, keepdims=True)
            positions = (frame_index - min_idx).reshape(-1)
            cos, sin = rope_frequencies(positions, self.head_dim)
            cos_seq = mx.broadcast_to(cos[:, None, :], (b * t, k + 1, self.head_dim)).reshape(b, t * (k + 1), self.head_dim)
            sin_seq = mx.broadcast_to(sin[:, None, :], (b * t, k + 1, self.head_dim)).reshape(b, t * (k + 1), self.head_dim)
            rope_seq = (cos_seq, sin_seq)
            rope_b1 = (cos_seq[:1], sin_seq[:1])

        video = None if cached_video_kv is not None else video_features.reshape(b * t, video_features.shape[-2], video_features.shape[-1])
        half = self.num_layers // 2
        skips = []

        if use_dedup0:
            ref_exp0 = mx.broadcast_to(nodes_ref[:1, None, :, :], (1, t, k, self.node_dim))
            x_in0 = mx.concatenate([nodes[:1], ref_exp0], axis=-1).reshape(t, k, 2 * self.node_dim)
            x0 = self.node_proj_in(x_in0.astype(self.node_proj_in.weight.dtype)).astype(mx.float32)
            x0 = x0 + self._get_node_index_emb(k)[None, :, :]
            t_emb0 = timesteps_embedding(flow_step[:1].reshape(-1), self.width)
            flow_tok0 = self.flow_step_embedder(
                t_emb0.astype(self.flow_step_embedder.linear_1.weight.dtype), use_metal=use_metal
            ).astype(mx.float32)
            x0 = mx.concatenate([flow_tok0[:, None, :], x0], axis=1)
            x = self.blocks[0].forward_dedup_first(
                x0,
                rope_b1,
                num_frames=t,
                identity=id_mapped,
                compute_dtype=compute_dtype,
                use_metal=use_metal,
                cached_video_kv=cached_video_kv[0],
                cached_identity_kv=None if cached_identity_kv is None else cached_identity_kv[0],
            )
            if 0 < half:
                skips.append(x)
            start_layer = 1
        else:
            ref_exp = mx.broadcast_to(nodes_ref[:, None, :, :], (b, t, k, self.node_dim))
            x_in = mx.concatenate([nodes, ref_exp], axis=-1).reshape(b * t, k, 2 * self.node_dim)
            x = self.node_proj_in(x_in.astype(self.node_proj_in.weight.dtype)).astype(mx.float32)
            x = x + self._get_node_index_emb(k)[None, :, :]
            t_emb = timesteps_embedding(flow_step.reshape(-1), self.width)
            flow_tok = self.flow_step_embedder(
                t_emb.astype(self.flow_step_embedder.linear_1.weight.dtype), use_metal=use_metal
            ).astype(mx.float32)
            x = mx.concatenate([flow_tok[:, None, :], x], axis=1)
            start_layer = 0

        for layer in range(start_layer, self.num_layers):
            block = self.blocks[layer]
            skip = skips.pop() if layer > half else None
            v_kv = None if cached_video_kv is None else cached_video_kv[layer]
            i_kv = None if cached_identity_kv is None else cached_identity_kv[layer]
            x = block(
                x,
                video,
                id_mapped,
                rope_seq,
                num_frames=t,
                skip=skip,
                compute_dtype=compute_dtype,
                use_metal=use_metal,
                cached_video_kv=v_kv,
                cached_identity_kv=i_kv,
                uncond_zero_half=uncond_zero_half,
            )
            if layer < half:
                skips.append(x)

        x_norm = self.norm_out(x, out_dtype=self.node_proj_out.weight.dtype, use_metal=use_metal)
        out = self.node_proj_out(x_norm[:, -k:, :]).astype(mx.float32)
        return out.reshape(b, t, k, self.node_dim)

    @classmethod
    def from_raw_safetensors(cls, folder, compute_dtype=mx.float16, fuse_qkv=True, quant_bits=None):
        with open(os.path.join(folder, "config.json"), "r") as f:
            cfg = json.load(f)
        model = cls(**cfg)
        raw = mx.load(os.path.join(folder, "model.safetensors"))
        mapped = {}
        for k, v in raw.items():
            nk = k
            nk = nk.replace(".ff.net.0.proj.", ".ff.fc1.")
            nk = nk.replace(".ff.net.2.", ".ff.fc2.")
            nk = nk.replace(".to_out.0.", ".to_out.")
            is_norm_or_head = (
                "norm" in nk
                or nk.startswith("node_proj_")
                or nk.startswith("node_index_embedder")
                or nk.startswith("flow_step_embedder")
                or nk.startswith("identity_maps")
            )
            mapped[nk] = v.astype(mx.float32) if is_norm_or_head else v.astype(compute_dtype)
        model.load_weights(list(mapped.items()), strict=True)
        if fuse_qkv:
            model.fuse_qkv()
        if quant_bits in (4, 8):
            model.quantize_blocks(bits=quant_bits)
        mx.eval(model.parameters())
        return model

    @classmethod
    def from_mlx_safetensors(cls, config_path, weights_path, quant_bits=None, fused_qkv=True):
        with open(config_path, "r") as f:
            cfg = json.load(f)
        model = cls(**cfg)
        if fused_qkv:
            model.fuse_qkv()
        if quant_bits in (4, 8):
            model.quantize_blocks(bits=quant_bits)
        weights = mx.load(weights_path)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model


class SelfAttentionFactor(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = HeadRMSNorm(self.head_dim, eps=1.1920929e-7)
        self.k_norm = HeadRMSNorm(self.head_dim, eps=1.1920929e-7)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x, use_metal=True):
        b, n, c = x.shape
        h, d = self.num_heads, self.head_dim
        qkv = self.qkv(x)
        if use_metal and d == 128:
            q, k, v = metal_qkv_rmsnorm_transpose(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                h,
                eps=self.q_norm.eps,
                out_dtype=qkv.dtype,
            )
        else:
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = self.q_norm(q.reshape(b, n, h, d).transpose(0, 2, 1, 3))
            k = self.k_norm(k.reshape(b, n, h, d).transpose(0, 2, 1, 3))
            v = v.reshape(b, n, h, d).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.proj(out)


class MLPFactor(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def __call__(self, x, use_metal=True):
        return self.fc2(_gelu_exact(self.fc1(x), use_metal=use_metal))


class TransformerBlockFactor(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm_attn = FP32LayerNorm(dim, eps=1e-5)
        self.attn = SelfAttentionFactor(dim, num_heads)
        self.norm_mlp = FP32LayerNorm(dim, eps=1e-5)
        self.mlp = MLPFactor(dim, int(dim * mlp_ratio))

    def __call__(self, x, compute_dtype=mx.bfloat16, use_metal=True):
        h = self.norm_attn(x, out_dtype=compute_dtype, use_metal=use_metal)
        attn_out = self.attn(h, use_metal=use_metal)
        x, h_mlp = _res_ln_f32(
            x,
            attn_out,
            self.norm_mlp.weight,
            self.norm_mlp.bias,
            eps=self.norm_mlp.eps,
            out_dtype=compute_dtype,
            use_metal=use_metal,
        )
        return x + self.mlp(h_mlp, use_metal=use_metal).astype(mx.float32)


class TwoStreamTransformer(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        node_dim=9,
        node_num_freqs=8,
        hidden_dim=2048,
        depth=6,
        stream_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.token_proj_in = nn.Linear(in_dim, hidden_dim)
        self.token_blocks = [
            TransformerBlockFactor(hidden_dim, num_heads, mlp_ratio) for _ in range(stream_depth)
        ]
        self.node_embedder = FrequencyEmbedding(node_num_freqs, input_dim=3)
        self.node_proj_in = nn.Linear(self.node_embedder.out_dim + node_dim - 3, hidden_dim)
        self.node_index_embedder = SinusoidalEmbedding(hidden_dim)
        self.node_blocks = [
            TransformerBlockFactor(hidden_dim, num_heads, mlp_ratio) for _ in range(stream_depth)
        ]
        self.joint_blocks = [
            TransformerBlockFactor(hidden_dim, num_heads, mlp_ratio) for _ in range(depth)
        ]
        self.norm_out = FP32LayerNorm(hidden_dim, eps=1e-5)
        self.proj_out = nn.Linear(hidden_dim, out_dim)

    def quantize_blocks(self, bits=8, group_size=64):
        def _pred(path, module):
            if not isinstance(module, nn.Linear):
                return False
            if not (path.startswith("token_blocks.") or path.startswith("node_blocks.") or path.startswith("joint_blocks.")):
                return False
            in_dim = module.weight.shape[1]
            return in_dim >= 256 and in_dim % group_size == 0

        nn.quantize(self, group_size=group_size, bits=bits, class_predicate=_pred)

    def embed_tokens(self, tokens, compute_dtype=mx.bfloat16, use_metal=True):
        h = self.token_proj_in(tokens.astype(self.token_proj_in.weight.dtype)).astype(mx.float32)
        for blk in self.token_blocks:
            h = blk(h, compute_dtype=compute_dtype, use_metal=use_metal)
        return h

    def embed_nodes(self, nodes, compute_dtype=mx.bfloat16, use_metal=True):
        pos_emb = self.node_embedder(nodes[..., :3])
        inp = mx.concatenate([pos_emb, nodes[..., 3:].astype(mx.float32)], axis=-1)
        h = self.node_proj_in(inp.astype(self.node_proj_in.weight.dtype)).astype(mx.float32)
        idx = mx.arange(h.shape[1], dtype=mx.float32)
        h = h + self.node_index_embedder(idx).astype(mx.float32)[None, :, :]
        for blk in self.node_blocks:
            h = blk(h, compute_dtype=compute_dtype, use_metal=use_metal)
        return h

    def joint(self, h_tokens, h_nodes, compute_dtype=mx.bfloat16, use_metal=True):
        x = mx.concatenate([h_nodes, h_tokens], axis=1)
        for blk in self.joint_blocks:
            x = blk(x, compute_dtype=compute_dtype, use_metal=use_metal)
        tok_out = x[:, -h_tokens.shape[1] :, :]
        normed = self.norm_out(tok_out, out_dtype=self.proj_out.weight.dtype, use_metal=use_metal)
        return self.proj_out(normed).astype(mx.float32)

    @classmethod
    def from_raw_safetensors(cls, folder, compute_dtype=mx.bfloat16, quant_bits=None):
        with open(os.path.join(folder, "config.json"), "r") as f:
            cfg = json.load(f)
        model = cls(**cfg)
        raw = mx.load(os.path.join(folder, "model.safetensors"))
        mapped = {}
        for k, v in raw.items():
            is_norm_or_io = (
                "norm" in k
                or k.startswith("token_proj_in")
                or k.startswith("node_proj_in")
                or k.startswith("node_index_embedder")
                or k.startswith("proj_out")
            )
            mapped[k] = v.astype(mx.float32) if is_norm_or_io else v.astype(compute_dtype)
        model.load_weights(list(mapped.items()), strict=True)
        if quant_bits in (4, 8):
            model.quantize_blocks(bits=quant_bits)
        mx.eval(model.parameters())
        return model

    @classmethod
    def from_mlx_safetensors(cls, config_path, weights_path, quant_bits=None):
        with open(config_path, "r") as f:
            cfg = json.load(f)
        model = cls(**cfg)
        if quant_bits in (4, 8):
            model.quantize_blocks(bits=quant_bits)
        weights = mx.load(weights_path)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model


class Decoupler(TwoStreamTransformer):
    def __init__(self, latent_dim=64, identity_dim=64, **kwargs):
        super().__init__(in_dim=latent_dim, out_dim=identity_dim, **kwargs)
        self.identity_dim = identity_dim

    def __call__(self, latent, nodes, compute_dtype=mx.bfloat16, use_metal=True):
        return self.joint(
            self.embed_tokens(latent, compute_dtype=compute_dtype, use_metal=use_metal),
            self.embed_nodes(nodes, compute_dtype=compute_dtype, use_metal=use_metal),
            compute_dtype=compute_dtype,
            use_metal=use_metal,
        )

    def normalize(self, identity):
        xf = identity.astype(mx.float32)
        mean = mx.mean(xf, axis=-1, keepdims=True)
        var = mx.mean((xf - mean) * (xf - mean), axis=-1, keepdims=True)
        return (xf - mean) * mx.rsqrt(var + 1e-5)


class Coupler(TwoStreamTransformer):
    def __init__(self, identity_dim=64, latent_dim=64, **kwargs):
        super().__init__(in_dim=identity_dim, out_dim=latent_dim, **kwargs)

    def __call__(self, identity, nodes, compute_dtype=mx.bfloat16, use_metal=True):
        b, t = nodes.shape[0], nodes.shape[1]
        h_id = self.embed_tokens(identity, compute_dtype=compute_dtype, use_metal=use_metal)
        h_id = mx.repeat(h_id, t, axis=0)
        h_nodes = self.embed_nodes(nodes.reshape(b * t, nodes.shape[2], nodes.shape[3]), compute_dtype=compute_dtype, use_metal=use_metal)
        latent = self.joint(h_id, h_nodes, compute_dtype=compute_dtype, use_metal=use_metal)
        return latent.reshape(b, t, latent.shape[1], latent.shape[2])


class Dinov2Layer(nn.Module):
    def __init__(self, dim=1024, num_heads=16, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = FP32LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ls1 = mx.ones((dim,), dtype=mx.float32)
        self.norm2 = FP32LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio, bias=True)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim, bias=True)
        self.ls2 = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x, compute_dtype=mx.bfloat16, use_metal=True):
        b, n, c = x.shape
        h_in = self.norm1(x, out_dtype=compute_dtype, use_metal=use_metal)
        qkv = self.qkv(h_in)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = self.proj(attn.transpose(0, 2, 1, 3).reshape(b, n, c)).astype(mx.float32)
        x = x + attn * self.ls1

        h_mlp = self.norm2(x, out_dtype=compute_dtype, use_metal=use_metal)
        mlp_out = self.fc2(_gelu_exact(self.fc1(h_mlp), use_metal=use_metal)).astype(mx.float32)
        return x + mlp_out * self.ls2


class Dinov2Encoder(nn.Module):
    def __init__(self, hidden_size=1024, num_layers=24, num_heads=16, patch_size=14, image_size=518):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.cls_token = mx.zeros((1, 1, hidden_size), dtype=mx.float32)
        num_patches = (image_size // patch_size) ** 2
        self.position_embeddings = mx.zeros((1, num_patches + 1, hidden_size), dtype=mx.float32)
        self.patch_proj = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True)
        self.layers = [Dinov2Layer(hidden_size, num_heads) for _ in range(num_layers)]
        self.layernorm = FP32LayerNorm(hidden_size, eps=1e-6)
        self._interp_pos_cache = {}

    def _bicubic_resize_2d(self, grid, out_h, out_w):
        in_h, in_w, c = grid.shape
        def _cubic_weights(x):
            ax = np.abs(x)
            w = np.zeros_like(ax, dtype=np.float64)
            m1 = ax < 1.0
            m2 = (ax >= 1.0) & (ax < 2.0)
            a = -0.75
            w[m1] = ((a + 2.0) * ax[m1] ** 3) - ((a + 3.0) * ax[m1] ** 2) + 1.0
            w[m2] = (a * ax[m2] ** 3) - (5.0 * a * ax[m2] ** 2) + (8.0 * a * ax[m2]) - 4.0 * a
            return w

        def _interp_1d(arr, in_len, out_len, scale_len):
            scale = in_len / scale_len
            coords = (np.arange(out_len, dtype=np.float64) + 0.5) * scale - 0.5
            base = np.floor(coords).astype(np.int64)
            offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
            idx = np.clip(base[:, None] + offsets[None, :], 0, in_len - 1)
            dist = coords[:, None] - (base[:, None] + offsets[None, :])
            w = _cubic_weights(dist)
            w = w / np.sum(w, axis=1, keepdims=True)
            gathered = arr[idx]
            return np.tensordot(w, np.ones(1), axes=0)[..., 0] if False else np.einsum("ij,ij...->i...", w, gathered)

        tmp = _interp_1d(grid.astype(np.float64), in_h, out_h, float(out_h))
        tmp_t = np.transpose(tmp, (1, 0, 2))
        out_t = _interp_1d(tmp_t, in_w, out_w, float(out_w))
        return np.transpose(out_t, (1, 0, 2)).astype(np.float32)

    def _get_pos_embed(self, gh, gw):
        key = (gh, gw)
        cached = self._interp_pos_cache.get(key)
        if cached is not None:
            return cached
        pos = np.asarray(self.position_embeddings, dtype=np.float32)
        cls_pos = pos[:, :1, :]
        patch_pos = pos[:, 1:, :]
        orig_n = int(round(math.sqrt(patch_pos.shape[1])))
        if orig_n == gh and orig_n == gw:
            out = mx.array(pos, dtype=mx.float32)
            self._interp_pos_cache[key] = out
            return out
        grid = patch_pos.reshape(orig_n, orig_n, self.hidden_size)
        interp_np = self._bicubic_resize_2d(grid, gh, gw).reshape(1, gh * gw, self.hidden_size)
        out = mx.array(np.concatenate([cls_pos, interp_np], axis=1), dtype=mx.float32)
        mx.eval(out)
        self._interp_pos_cache[key] = out
        return out

    def __call__(self, pixel_values_nhwc, compute_dtype=mx.bfloat16, use_metal=True):
        b, h, w, _ = pixel_values_nhwc.shape
        gh = h // self.patch_size
        gw = w // self.patch_size
        patches = self.patch_proj(pixel_values_nhwc.astype(self.patch_proj.weight.dtype))
        patches = patches.reshape(b, gh * gw, self.hidden_size).astype(mx.float32)
        cls = mx.broadcast_to(self.cls_token, (b, 1, self.hidden_size))
        x = mx.concatenate([cls, patches], axis=1) + self._get_pos_embed(gh, gw)
        for layer in self.layers:
            x = layer(x, compute_dtype=compute_dtype, use_metal=use_metal)
        return self.layernorm(x, out_dtype=mx.float32, use_metal=use_metal)

    @classmethod
    def from_pretrained(cls, folder, compute_dtype=mx.bfloat16):
        with open(os.path.join(folder, "config.json"), "r") as f:
            cfg = json.load(f)
        model = cls(
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_hidden_layers"],
            num_heads=cfg["num_attention_heads"],
            patch_size=cfg["patch_size"],
            image_size=cfg["image_size"],
        )
        raw = mx.load(os.path.join(folder, "model.safetensors"))
        mapped = {
            "cls_token": raw["embeddings.cls_token"].astype(mx.float32),
            "position_embeddings": raw["embeddings.position_embeddings"].astype(mx.float32),
            "patch_proj.weight": raw["embeddings.patch_embeddings.projection.weight"].transpose(0, 2, 3, 1).astype(compute_dtype),
            "patch_proj.bias": raw["embeddings.patch_embeddings.projection.bias"].astype(compute_dtype),
            "layernorm.weight": raw["layernorm.weight"].astype(mx.float32),
            "layernorm.bias": raw["layernorm.bias"].astype(mx.float32),
        }
        for i in range(cfg["num_hidden_layers"]):
            p = f"encoder.layer.{i}"
            d = f"layers.{i}"
            mapped[f"{d}.norm1.weight"] = raw[f"{p}.norm1.weight"].astype(mx.float32)
            mapped[f"{d}.norm1.bias"] = raw[f"{p}.norm1.bias"].astype(mx.float32)
            mapped[f"{d}.qkv.weight"] = mx.concatenate([
                raw[f"{p}.attention.attention.query.weight"],
                raw[f"{p}.attention.attention.key.weight"],
                raw[f"{p}.attention.attention.value.weight"],
            ], axis=0).astype(compute_dtype)
            mapped[f"{d}.qkv.bias"] = mx.concatenate([
                raw[f"{p}.attention.attention.query.bias"],
                raw[f"{p}.attention.attention.key.bias"],
                raw[f"{p}.attention.attention.value.bias"],
            ], axis=0).astype(compute_dtype)
            mapped[f"{d}.proj.weight"] = raw[f"{p}.attention.output.dense.weight"].astype(compute_dtype)
            mapped[f"{d}.proj.bias"] = raw[f"{p}.attention.output.dense.bias"].astype(compute_dtype)
            mapped[f"{d}.ls1"] = raw[f"{p}.layer_scale1.lambda1"].astype(mx.float32)
            mapped[f"{d}.norm2.weight"] = raw[f"{p}.norm2.weight"].astype(mx.float32)
            mapped[f"{d}.norm2.bias"] = raw[f"{p}.norm2.bias"].astype(mx.float32)
            mapped[f"{d}.fc1.weight"] = raw[f"{p}.mlp.fc1.weight"].astype(compute_dtype)
            mapped[f"{d}.fc1.bias"] = raw[f"{p}.mlp.fc1.bias"].astype(compute_dtype)
            mapped[f"{d}.fc2.weight"] = raw[f"{p}.mlp.fc2.weight"].astype(compute_dtype)
            mapped[f"{d}.fc2.bias"] = raw[f"{p}.mlp.fc2.bias"].astype(compute_dtype)
            mapped[f"{d}.ls2"] = raw[f"{p}.layer_scale2.lambda1"].astype(mx.float32)
        model.load_weights(list(mapped.items()), strict=True)
        mx.eval(model.parameters())
        return model


class TripoSGCrossBlock(nn.Module):
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm2 = FP32LayerNorm(dim, eps=1e-5)
        self.norm_cross = FP32LayerNorm(dim, eps=1e-5)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.norm3 = FP32LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def __call__(self, x, context, compute_dtype=mx.bfloat16, use_metal=True):
        b, n, c = x.shape
        m = context.shape[1]
        h_q = self.norm2(x, out_dtype=compute_dtype, use_metal=use_metal)
        h_kv = self.norm_cross(context, out_dtype=compute_dtype, use_metal=use_metal)
        q = self.to_q(h_q).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(h_kv).reshape(b, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(h_kv).reshape(b, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = self.to_out(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x, h_ff = _res_ln_f32(
            x, attn, self.norm3.weight, self.norm3.bias, eps=1e-5, out_dtype=compute_dtype, use_metal=use_metal
        )
        return x + self.fc2(_gelu_exact(self.fc1(h_ff), use_metal=use_metal)).astype(mx.float32)


class TripoSGSelfBlock(nn.Module):
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = FP32LayerNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.norm3 = FP32LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def __call__(self, x, compute_dtype=mx.bfloat16, use_metal=True):
        b, n, c = x.shape
        h = self.norm1(x, out_dtype=compute_dtype, use_metal=use_metal)
        q, k, v = mx.split(self.qkv(h), 3, axis=-1)
        q = q.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = self.to_out(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x, h_ff = _res_ln_f32(
            x, attn, self.norm3.weight, self.norm3.bias, eps=1e-5, out_dtype=compute_dtype, use_metal=use_metal
        )
        return x + self.fc2(_gelu_exact(self.fc1(h_ff), use_metal=use_metal)).astype(mx.float32)


class TripoSGVAEEncoder(nn.Module):
    def __init__(self, in_channels=3, embed_frequency=8, width=512, num_heads=8, num_layers=8, latent_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.embedder = FrequencyEmbedding(num_freqs=embed_frequency, input_dim=in_channels)
        self.proj_in = nn.Linear(self.embedder.out_dim + 3, width)
        self.cross_block = TripoSGCrossBlock(width, num_heads)
        self.self_blocks = [TripoSGSelfBlock(width, num_heads) for _ in range(num_layers)]
        self.norm_out = FP32LayerNorm(width, eps=1e-5)
        self.quant = nn.Linear(width, 2 * latent_channels)

    def _embed_surface(self, surfaces):
        c = self.in_channels
        return mx.concatenate([self.embedder(surfaces[..., :c]), surfaces[..., c:].astype(mx.float32)], axis=-1)

    def __call__(self, queries, surfaces, compute_dtype=mx.bfloat16, use_metal=True):
        q_emb = self._embed_surface(queries)
        s_emb = self._embed_surface(surfaces)
        h = self.proj_in(q_emb.astype(self.proj_in.weight.dtype)).astype(mx.float32)
        ctx = self.proj_in(s_emb.astype(self.proj_in.weight.dtype)).astype(mx.float32)
        h = self.cross_block(h, ctx, compute_dtype=compute_dtype, use_metal=use_metal)
        for blk in self.self_blocks:
            h = blk(h, compute_dtype=compute_dtype, use_metal=use_metal)
        h = self.norm_out(h, out_dtype=self.quant.weight.dtype, use_metal=use_metal)
        moments = self.quant(h).astype(mx.float32)
        return mx.split(moments, 2, axis=-1)[0]

    @classmethod
    def from_pretrained(cls, vae_dir, compute_dtype=mx.float16):
        with open(os.path.join(vae_dir, "config.json"), "r") as f:
            cfg = json.load(f)
        h = cfg["num_attention_heads"]
        w = cfg["width_encoder"]
        d = w // h
        model = cls(
            in_channels=cfg["in_channels"],
            embed_frequency=cfg["embed_frequency"],
            width=w,
            num_heads=h,
            num_layers=cfg["num_layers_encoder"],
            latent_channels=cfg["latent_channels"],
        )
        raw = mx.load(os.path.join(vae_dir, "diffusion_pytorch_model.safetensors"))
        kv_raw = mx.concatenate([
            raw["encoder.blocks.0.attn2.to_k.weight"],
            raw["encoder.blocks.0.attn2.to_v.weight"],
        ], axis=0).reshape(h, 2, d, w)
        k0_w = kv_raw[:, 0, :, :].reshape(w, w)
        v0_w = kv_raw[:, 1, :, :].reshape(w, w)
        mapped = {
            "proj_in.weight": raw["encoder.proj_in.weight"].astype(mx.float32),
            "proj_in.bias": raw["encoder.proj_in.bias"].astype(mx.float32),
            "norm_out.weight": raw["encoder.norm_out.weight"].astype(mx.float32),
            "norm_out.bias": raw["encoder.norm_out.bias"].astype(mx.float32),
            "quant.weight": raw["quant.weight"].astype(mx.float32),
            "quant.bias": raw["quant.bias"].astype(mx.float32),
            "cross_block.norm2.weight": raw["encoder.blocks.0.norm2.weight"].astype(mx.float32),
            "cross_block.norm2.bias": raw["encoder.blocks.0.norm2.bias"].astype(mx.float32),
            "cross_block.norm_cross.weight": raw["encoder.blocks.0.attn2.norm_cross.weight"].astype(mx.float32),
            "cross_block.norm_cross.bias": raw["encoder.blocks.0.attn2.norm_cross.bias"].astype(mx.float32),
            "cross_block.to_q.weight": raw["encoder.blocks.0.attn2.to_q.weight"].astype(compute_dtype),
            "cross_block.to_k.weight": k0_w.astype(compute_dtype),
            "cross_block.to_v.weight": v0_w.astype(compute_dtype),
            "cross_block.to_out.weight": raw["encoder.blocks.0.attn2.to_out.0.weight"].astype(compute_dtype),
            "cross_block.to_out.bias": raw["encoder.blocks.0.attn2.to_out.0.bias"].astype(compute_dtype),
            "cross_block.norm3.weight": raw["encoder.blocks.0.norm3.weight"].astype(mx.float32),
            "cross_block.norm3.bias": raw["encoder.blocks.0.norm3.bias"].astype(mx.float32),
            "cross_block.fc1.weight": raw["encoder.blocks.0.ff.net.0.proj.weight"].astype(compute_dtype),
            "cross_block.fc1.bias": raw["encoder.blocks.0.ff.net.0.proj.bias"].astype(compute_dtype),
            "cross_block.fc2.weight": raw["encoder.blocks.0.ff.net.2.weight"].astype(compute_dtype),
            "cross_block.fc2.bias": raw["encoder.blocks.0.ff.net.2.bias"].astype(compute_dtype),
        }
        for i in range(cfg["num_layers_encoder"]):
            src = f"encoder.blocks.{i + 1}"
            dst = f"self_blocks.{i}"
            qkv_raw = mx.concatenate([
                raw[f"{src}.attn1.to_q.weight"],
                raw[f"{src}.attn1.to_k.weight"],
                raw[f"{src}.attn1.to_v.weight"],
            ], axis=0).reshape(h, 3, d, w)
            qkv_fixed = mx.concatenate([
                qkv_raw[:, 0, :, :].reshape(w, w),
                qkv_raw[:, 1, :, :].reshape(w, w),
                qkv_raw[:, 2, :, :].reshape(w, w),
            ], axis=0)
            mapped[f"{dst}.norm1.weight"] = raw[f"{src}.norm1.weight"].astype(mx.float32)
            mapped[f"{dst}.norm1.bias"] = raw[f"{src}.norm1.bias"].astype(mx.float32)
            mapped[f"{dst}.qkv.weight"] = qkv_fixed.astype(compute_dtype)
            mapped[f"{dst}.to_out.weight"] = raw[f"{src}.attn1.to_out.0.weight"].astype(compute_dtype)
            mapped[f"{dst}.to_out.bias"] = raw[f"{src}.attn1.to_out.0.bias"].astype(compute_dtype)
            mapped[f"{dst}.norm3.weight"] = raw[f"{src}.norm3.weight"].astype(mx.float32)
            mapped[f"{dst}.norm3.bias"] = raw[f"{src}.norm3.bias"].astype(mx.float32)
            mapped[f"{dst}.fc1.weight"] = raw[f"{src}.ff.net.0.proj.weight"].astype(compute_dtype)
            mapped[f"{dst}.fc1.bias"] = raw[f"{src}.ff.net.0.proj.bias"].astype(compute_dtype)
            mapped[f"{dst}.fc2.weight"] = raw[f"{src}.ff.net.2.weight"].astype(compute_dtype)
            mapped[f"{dst}.fc2.bias"] = raw[f"{src}.ff.net.2.bias"].astype(compute_dtype)
        model.load_weights(list(mapped.items()), strict=True)
        mx.eval(model.parameters())
        return model


class FlowSampler:
    def __init__(self, num_steps=15, shift=3.0, guidance_scale=1.4):
        self.num_steps = num_steps
        self.shift = shift
        self.guidance_scale = guidance_scale

    def schedule(self):
        s = self.num_steps
        steps = np.arange(1, s + 1, dtype=np.float64) / float(s)
        steps = self.shift * steps / (1.0 + (self.shift - 1.0) * steps)
        times = (steps.astype(np.float32) * 1000.0)[::-1].copy()
        flow_steps = np.concatenate([times / 1000.0, np.zeros((1,), dtype=np.float32)])
        return mx.array(times, dtype=mx.float32), mx.array(flow_steps, dtype=mx.float32)

    def sample(
        self,
        velocity_fn,
        noise,
        known,
        known_values,
        pinned,
    ):
        times, flow_steps = self.schedule()
        known_mask = known[..., None, None]
        pinned_mask = pinned[..., None, None]
        x = mx.where(known_mask, known_values, noise)
        known_cfg = mx.concatenate([known, known], axis=0).astype(mx.float32)
        not_known_cfg = 1.0 - known_cfg
        for i in range(self.num_steps):
            flow_step = mx.broadcast_to(times[i], known_cfg.shape) * not_known_cfg
            x_cfg = mx.concatenate([x, x], axis=0)
            v_all = velocity_fn(x_cfg, flow_step)
            v_uncond, v_cond = mx.split(v_all, 2, axis=0)
            vel = v_uncond + self.guidance_scale * (v_cond - v_uncond)
            dt = flow_steps[i] - flow_steps[i + 1]
            step = x + dt * vel
            x = mx.where(known_mask, x, step)
            s_next = flow_steps[i + 1]
            pinned_val = (1.0 - s_next) * known_values + s_next * noise
            x = mx.where(pinned_mask, pinned_val, x)
            mx.eval(x)
        return x

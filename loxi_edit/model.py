import json
import math
import os
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .metal_kernels import (
    adaln_modulate_metal,
    adaln_modulate_mlx,
    fused_gated_res_layernorm_metal,
    fused_res_adaln_metal,
    gated_residual_metal,
    rope_bhsd_metal,
    rope_bhsd_mlx,
    rope_bshd_to_bhsd_metal,
    sla_flash_attn_metal,
)


_GELU_APPROX = mx.compile(nn.gelu_approx)


def sinusoidal_embedding_1d(dim, position):
    half = dim // 2
    pos = np.asarray(position, dtype=np.float64).reshape(-1)
    freqs = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    sinusoid = np.outer(pos, freqs)
    emb = np.concatenate([np.cos(sinusoid), np.sin(sinusoid)], axis=1)
    return mx.array(emb.astype(np.float32))


def rope_params_np(max_seq_len, dim, theta=10000.0):
    freqs = np.outer(
        np.arange(max_seq_len, dtype=np.float64),
        1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim),
    )
    return np.cos(freqs) + 1j * np.sin(freqs)


def build_loxi_rope_tables(height, width, head_dim=128):
    h, w = height // 16, width // 16
    frame_len = h * w
    d = head_dim
    freqs = np.concatenate(
        [
            rope_params_np(1024, d - 4 * (d // 6)),
            rope_params_np(1024, 2 * (d // 6)),
            rope_params_np(1024, 2 * (d // 6)),
        ],
        axis=1,
    )
    visual_id_freqs = rope_params_np(1024, d)
    c = d // 2
    s0 = c - 2 * (c // 3)
    s1 = c // 3
    f0 = freqs[:6, :s0].reshape(6, 1, 1, s0)
    f1 = freqs[:h, s0 : s0 + s1].reshape(1, h, 1, s1)
    f2 = freqs[:w, s0 + s1 :].reshape(1, 1, w, s1)
    f0 = np.broadcast_to(f0, (6, h, w, s0))
    f1 = np.broadcast_to(f1, (6, h, w, s1))
    f2 = np.broadcast_to(f2, (6, h, w, s1))
    grid = np.concatenate([f0, f1, f2], axis=-1).reshape(6 * frame_len, c)
    freqs_ref = grid * visual_id_freqs[1:2, :]
    freqs_img = grid[:frame_len] * visual_id_freqs[2:3, :]

    def split_ri(z):
        return (
            mx.array(np.ascontiguousarray(z.real.astype(np.float32))),
            mx.array(np.ascontiguousarray(z.imag.astype(np.float32))),
        )

    tables = {}
    fk0 = np.concatenate([freqs_img, grid[: 2 * frame_len], freqs_ref[: 2 * frame_len]], axis=0)
    tables[0] = {"q": split_ri(fk0), "k": split_ri(fk0)}
    for start_idx in range(2, 6):
        fq = np.concatenate(
            [
                grid[start_idx * frame_len : (start_idx + 1) * frame_len],
                freqs_ref[start_idx * frame_len : (start_idx + 1) * frame_len],
            ],
            axis=0,
        )
        fk = np.concatenate(
            [
                freqs_img,
                grid[: (start_idx + 1) * frame_len],
                freqs_ref[start_idx * frame_len : (start_idx + 1) * frame_len],
            ],
            axis=0,
        )
        tables[start_idx] = {"q": split_ri(fq), "k": split_ri(fk)}
    tables[6] = tables[5]
    return tables


def _sla_attention_mlx(q, k, v, n_ref_tokens, topk_ratio=0.15, blk=128):
    b, h, lq, d = q.shape
    lk = k.shape[2]
    nq = (lq + blk - 1) // blk
    nk = (lk + blk - 1) // blk
    pad_q = nq * blk - lq
    pad_k = nk * blk - lk
    qp = mx.pad(q, [(0, 0), (0, 0), (0, pad_q), (0, 0)]) if pad_q > 0 else q
    kp = mx.pad(k, [(0, 0), (0, 0), (0, pad_k), (0, 0)]) if pad_k > 0 else k
    k_centered = kp - mx.mean(kp, axis=2, keepdims=True)
    q_pool = mx.mean(qp.reshape(b, h, nq, blk, d), axis=3)
    k_pool = mx.mean(k_centered.reshape(b, h, nk, blk, d), axis=3)
    scores = mx.matmul(q_pool, k_pool.transpose(0, 1, 3, 2))
    n_sink = min((n_ref_tokens + blk - 1) // blk, nk)
    n_rest = nk - n_sink
    topk_rest = max(1, min(n_rest, int(topk_ratio * n_rest))) if n_rest > 0 else 0
    if topk_rest >= n_rest:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d))
    rest = scores[:, :, :, n_sink:]
    thresh = mx.sort(rest, axis=-1)[:, :, :, -topk_rest : -topk_rest + 1]
    keep_rest = rest >= thresh
    if n_sink > 0:
        keep_sink = mx.ones((b, h, nq, n_sink), dtype=mx.bool_)
        block_mask = mx.concatenate([keep_sink, keep_rest], axis=-1)
    else:
        block_mask = keep_rest
    token_mask = mx.repeat(mx.repeat(block_mask, blk, axis=2), blk, axis=3)[:, :, :lq, :lk]
    attn_mask = mx.where(token_mask, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d), mask=attn_mask)


class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class WanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.qkv = None
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def fuse_qkv(self):
        if self.qkv is not None:
            return
        merged = nn.Linear(self.dim, 3 * self.dim)
        merged.weight = mx.concatenate([self.q.weight, self.k.weight, self.v.weight], axis=0)
        merged.bias = mx.concatenate([self.q.bias, self.k.bias, self.v.bias], axis=0)
        self.qkv = merged
        self.q = None
        self.k = None
        self.v = None

    def __call__(self, x, frame_len, freqs, kv_cache_k, kv_cache_v, start_idx, use_metal=True, use_sla=False, sla_topk=0.15, q_slice=None):
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim
        if self.qkv is not None:
            qkv = self.qkv(x)
            q, k, v = mx.split(qkv, 3, axis=-1)
        else:
            q = self.q(x)
            k = self.k(x)
            v = self.v(x)
        if q_slice is not None:
            s_lo, s_hi = q_slice
            q = q[:, s_lo:s_hi, :]
            fq_r = freqs["q"][0][s_lo:s_hi]
            fq_i = freqs["q"][1][s_lo:s_hi]
            s_out = s_hi - s_lo
        else:
            fq_r, fq_i = freqs["q"][0], freqs["q"][1]
            s_out = s
        q = self.norm_q(q).reshape(b, s_out, n, d)
        k = self.norm_k(k).reshape(b, s, n, d).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, n, d).transpose(0, 2, 1, 3)

        if use_metal:
            qh = rope_bshd_to_bhsd_metal(q, fq_r, fq_i, out_dtype=v.dtype)
        else:
            qh = rope_bhsd_mlx(q.transpose(0, 2, 1, 3), fq_r, fq_i, out_dtype=v.dtype)

        rope_k_fn = rope_bhsd_metal if use_metal else rope_bhsd_mlx
        if start_idx == 0:
            fl3 = frame_len * 3
            new_k_cache = mx.concatenate([k[:, :, :fl3, :], kv_cache_k[:, :, fl3:, :]], axis=2)
            new_v_cache = mx.concatenate([v[:, :, :fl3, :], kv_cache_v[:, :, fl3:, :]], axis=2)
            kh = rope_k_fn(k, freqs["k"][0], freqs["k"][1], out_dtype=v.dtype)
            vh = v
        else:
            if start_idx <= 5:
                s0 = frame_len * (1 + start_idx)
                s1 = frame_len * (3 + start_idx)
                parts_k = [kv_cache_k[:, :, :s0, :], k]
                parts_v = [kv_cache_v[:, :, :s0, :], v]
                if s1 < kv_cache_k.shape[2]:
                    parts_k.append(kv_cache_k[:, :, s1:, :])
                    parts_v.append(kv_cache_v[:, :, s1:, :])
                new_k_cache = mx.concatenate(parts_k, axis=2)
                new_v_cache = mx.concatenate(parts_v, axis=2)
                active_len = s1
            else:
                new_k_cache = mx.concatenate(
                    [
                        kv_cache_k[:, :, : frame_len * 2, :],
                        kv_cache_k[:, :, frame_len * 3 : frame_len * 7, :],
                        k,
                    ],
                    axis=2,
                )
                new_v_cache = mx.concatenate(
                    [
                        kv_cache_v[:, :, : frame_len * 2, :],
                        kv_cache_v[:, :, frame_len * 3 : frame_len * 7, :],
                        v,
                    ],
                    axis=2,
                )
                active_len = frame_len * 8
            kh = rope_k_fn(new_k_cache[:, :, :active_len, :], freqs["k"][0], freqs["k"][1], out_dtype=v.dtype)
            vh = new_v_cache[:, :, :active_len, :]

        if use_sla and kh.shape[2] >= 256:
            if use_metal:
                attn = sla_flash_attn_metal(qh, kh, vh, n_ref_tokens=frame_len, topk_ratio=sla_topk)
            else:
                attn = _sla_attention_mlx(qh, kh, vh, n_ref_tokens=frame_len, topk_ratio=sla_topk)
        else:
            attn = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=self.scale)
        out = attn.transpose(0, 2, 1, 3).reshape(b, s_out, n * d)
        return self.o(out), new_k_cache, new_v_cache


class WanCrossAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)
        self._cached_kv = None
        self._cached_mask = None

    def set_cached_kv(self, k, v):
        lk = k.shape[2]
        if lk > 1:
            k_last = k[:, :, -1:, :]
            v_last = v[:, :, -1:, :]
            k_eq = mx.all(mx.abs(k - k_last) <= 1e-6, axis=(0, 1, 3))
            v_eq = mx.all(mx.abs(v - v_last) <= 1e-6, axis=(0, 1, 3))
            both_eq = np.array(k_eq & v_eq)
            n_tail = 0
            for flag in reversed(both_eq.tolist()):
                if flag:
                    n_tail += 1
                else:
                    break
            if n_tail > 1:
                n_keep = lk - n_tail + 1
                k = mx.contiguous(k[:, :, :n_keep, :])
                v = mx.contiguous(v[:, :, :n_keep, :])
                mask = np.zeros((1, 1, 1, n_keep), dtype=np.float32)
                mask[0, 0, 0, -1] = math.log(float(n_tail))
                self._cached_mask = mx.array(mask).astype(k.dtype)
                mx.eval(k, v, self._cached_mask)
                self._cached_kv = (k, v)
                return self._cached_kv
        self._cached_mask = None
        self._cached_kv = (k, v)
        return self._cached_kv

    def precompute_context_kv(self, context):
        b = context.shape[0]
        n, d = self.num_heads, self.head_dim
        k = self.norm_k(self.k(context)).reshape(b, -1, n, d).transpose(0, 2, 1, 3)
        v = self.v(context).reshape(b, -1, n, d).transpose(0, 2, 1, 3)
        return self.set_cached_kv(k, v)

    def __call__(self, x, context=None):
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).reshape(b, s, n, d).transpose(0, 2, 1, 3)
        if self._cached_kv is not None:
            k, v = self._cached_kv
            mask = self._cached_mask
        else:
            k = self.norm_k(self.k(context)).reshape(b, -1, n, d).transpose(0, 2, 1, 3)
            v = self.v(context).reshape(b, -1, n, d).transpose(0, 2, 1, 3)
            mask = None
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = attn.transpose(0, 2, 1, 3).reshape(b, s, n * d)
        return self.o(out)


class WanAttentionBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.self_attn = WanSelfAttention(dim, num_heads, eps=eps)
        self.norm3 = nn.LayerNorm(dim, eps=eps, affine=True)
        self.cross_attn = WanCrossAttention(dim, num_heads, eps=eps)
        self.ffn_0 = nn.Linear(dim, ffn_dim)
        self.ffn_2 = nn.Linear(ffn_dim, dim)
        self.modulation = mx.zeros((1, 6, dim))

    def __call__(self, x, e0, frame_len, freqs, context, kv_cache_k, kv_cache_v, start_idx, act_dtype, use_metal=True, use_sla=False, sla_topk=0.15, pre_mod=None, q_slice=None):
        if pre_mod is not None:
            e_0, e_1, e_2, e_3, e_4, e_5 = pre_mod
        else:
            mod = self.modulation.astype(mx.float32) + e0
            e_0 = mod[:, 0:1, :]
            e_1 = mod[:, 1:2, :]
            e_2 = mod[:, 2:3, :]
            e_3 = mod[:, 3:4, :]
            e_4 = mod[:, 4:5, :]
            e_5 = mod[:, 5:6, :]

        if use_metal:
            x_norm1 = adaln_modulate_metal(x, e_0, e_1, eps=self.eps, out_dtype=act_dtype)
        else:
            x_norm1 = adaln_modulate_mlx(x, e_0, e_1, eps=self.eps, out_dtype=act_dtype)

        y, new_k, new_v = self.self_attn(
            x_norm1,
            frame_len,
            freqs,
            kv_cache_k,
            kv_cache_v,
            start_idx,
            use_metal=use_metal,
            use_sla=use_sla,
            sla_topk=sla_topk,
            q_slice=q_slice,
        )
        if q_slice is not None:
            x = x[:, q_slice[0] : q_slice[1], :]
        if use_metal and self.dim <= 2048:
            x, x_norm3 = fused_gated_res_layernorm_metal(
                x, y, e_2, self.norm3.weight, self.norm3.bias, eps=self.eps, out_dtype=act_dtype
            )
            cross_out = self.cross_attn(x_norm3, context)
            x, x_norm2 = fused_res_adaln_metal(x, cross_out, e_3, e_4, eps=self.eps, out_dtype=act_dtype)
        else:
            if use_metal:
                x = gated_residual_metal(x, y, e_2)
            else:
                x = x.astype(mx.float32) + y.astype(mx.float32) * e_2

            x_norm3 = mx.fast.layer_norm(x.astype(mx.float32), self.norm3.weight.astype(mx.float32), self.norm3.bias.astype(mx.float32), self.eps).astype(act_dtype)
            x = x + self.cross_attn(x_norm3, context).astype(mx.float32)

            if use_metal:
                x_norm2 = adaln_modulate_metal(x, e_3, e_4, eps=self.eps, out_dtype=act_dtype)
            else:
                x_norm2 = adaln_modulate_mlx(x, e_3, e_4, eps=self.eps, out_dtype=act_dtype)

        ffn_h = _GELU_APPROX(self.ffn_0(x_norm2))
        y2 = self.ffn_2(ffn_h)
        if use_metal:
            x = gated_residual_metal(x, y2, e_5)
        else:
            x = x + y2.astype(mx.float32) * e_5
        return x, new_k, new_v


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size=(1, 2, 2), eps=1e-6):
        super().__init__()
        self.eps = eps
        self.out_dim = out_dim * math.prod(patch_size)
        self.head = nn.Linear(dim, self.out_dim)
        self.modulation = mx.zeros((1, 2, dim))

    def __call__(self, x, e, act_dtype, use_metal=True, pre_mod=None):
        if pre_mod is not None:
            e_0, e_1 = pre_mod
        else:
            mod = self.modulation.astype(mx.float32) + e[:, None, :]
            e_0 = mod[:, 0:1, :]
            e_1 = mod[:, 1:2, :]
        if use_metal:
            h = adaln_modulate_metal(x, e_0, e_1, eps=self.eps, out_dtype=act_dtype)
        else:
            h = adaln_modulate_mlx(x, e_0, e_1, eps=self.eps, out_dtype=act_dtype)
        return self.head(h)


class WanModel(nn.Module):
    def __init__(
        self,
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=1536,
        ffn_dim=8960,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=12,
        num_layers=30,
        eps=1e-6,
        dtype=mx.bfloat16,
        use_metal=True,
        use_sla=False,
        sla_topk=0.15,
    ):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.eps = eps
        self.dtype = dtype
        self.use_metal = use_metal
        self.use_sla = use_sla
        self.sla_topk = sla_topk

        self.patch_embedding_weight = mx.zeros((dim, patch_size[0], patch_size[1], patch_size[2], in_dim))
        self.patch_embedding_bias = mx.zeros((dim,))
        self.text_embedding_0 = nn.Linear(text_dim, dim)
        self.text_embedding_2 = nn.Linear(dim, dim)
        self.time_embedding_0 = nn.Linear(freq_dim, dim)
        self.time_embedding_2 = nn.Linear(dim, dim)
        self.time_projection_1 = nn.Linear(dim, dim * 6)
        self.blocks = [WanAttentionBlock(dim, ffn_dim, num_heads, eps=eps) for _ in range(num_layers)]
        self.head = Head(dim, out_dim, patch_size=self.patch_size, eps=eps)
        self._cached_time = {}
        self._cached_mods = {}
        self._context_precomputed = False

    def fuse_qkv(self):
        for blk in self.blocks:
            blk.self_attn.fuse_qkv()
        return self

    def precompute_context(self, context_raw):
        pad_len = self.text_len - context_raw.shape[1]
        if pad_len > 0:
            ctx = mx.pad(context_raw, [(0, 0), (0, pad_len), (0, 0)])
        else:
            ctx = context_raw
        ctx = ctx.astype(self.dtype)
        ctx = self.text_embedding_2(nn.gelu_approx(self.text_embedding_0(ctx)))
        for blk in self.blocks:
            blk.cross_attn.precompute_context_kv(ctx)
        self._context_precomputed = True
        mx.eval([kv for blk in self.blocks for kv in blk.cross_attn._cached_kv])
        return self

    def compute_time_embed(self, t_val):
        key = float(t_val)
        if key in self._cached_time:
            return self._cached_time[key]
        sin_emb = sinusoidal_embedding_1d(self.freq_dim, [key])
        w0 = self.time_embedding_0.weight.astype(mx.float32)
        b0 = self.time_embedding_0.bias.astype(mx.float32)
        w2 = self.time_embedding_2.weight.astype(mx.float32)
        b2 = self.time_embedding_2.bias.astype(mx.float32)
        wp = self.time_projection_1.weight.astype(mx.float32)
        bp = self.time_projection_1.bias.astype(mx.float32)
        e = nn.silu(sin_emb @ w0.T + b0) @ w2.T + b2
        e0 = (nn.silu(e) @ wp.T + bp).reshape(1, 6, self.dim)
        mx.eval(e, e0)
        self._cached_time[key] = (e, e0)
        return e, e0

    def _get_precomputed_mods(self, t_val, e, e0):
        key = float(t_val)
        cached = self._cached_mods.get(key)
        if cached is not None:
            return cached
        blk_mods = []
        to_eval = []
        for blk in self.blocks:
            mod = blk.modulation.astype(mx.float32) + e0
            parts = tuple(mx.contiguous(mod[:, j : j + 1, :]) for j in range(6))
            blk_mods.append(parts)
            to_eval.extend(parts)
        hmod = self.head.modulation.astype(mx.float32) + e[:, None, :]
        head_mod = (mx.contiguous(hmod[:, 0:1, :]), mx.contiguous(hmod[:, 1:2, :]))
        to_eval.extend(head_mod)
        mx.eval(to_eval)
        cached = (blk_mods, head_mod)
        self._cached_mods[key] = cached
        return cached

    def __call__(self, x_ndhwc, t_val, qk_freqs, kv_cache_k_list, kv_cache_v_list, start_idx, context=None, out_frame_slice=None):
        x = mx.conv3d(x_ndhwc, self.patch_embedding_weight, stride=self.patch_size, padding=(0, 0, 0)) + self.patch_embedding_bias
        b, f_p, h_p, w_p, c = x.shape
        frame_len = h_p * w_p
        x = x.reshape(b, f_p * frame_len, c)
        e, e0 = self.compute_time_embed(t_val)
        blk_mods, head_mod = self._get_precomputed_mods(t_val, e, e0)

        if not self._context_precomputed and context is not None:
            pad_len = self.text_len - context.shape[1]
            ctx = mx.pad(context, [(0, 0), (0, pad_len), (0, 0)]) if pad_len > 0 else context
            ctx = self.text_embedding_2(nn.gelu_approx(self.text_embedding_0(ctx.astype(self.dtype))))
        else:
            ctx = None

        last_q_slice = None
        out_f_p = f_p
        if out_frame_slice is not None:
            f_lo, f_hi = out_frame_slice
            last_q_slice = (f_lo * frame_len, f_hi * frame_len)
            out_f_p = f_hi - f_lo

        new_k_list = []
        new_v_list = []
        last_idx = len(self.blocks) - 1
        for idx, block in enumerate(self.blocks):
            x, nk, nv = block(
                x,
                e0,
                frame_len,
                qk_freqs,
                ctx,
                kv_cache_k_list[idx],
                kv_cache_v_list[idx],
                start_idx,
                act_dtype=self.dtype,
                use_metal=self.use_metal,
                use_sla=self.use_sla,
                sla_topk=self.sla_topk,
                pre_mod=blk_mods[idx],
                q_slice=last_q_slice if idx == last_idx else None,
            )
            new_k_list.append(nk)
            new_v_list.append(nv)

        x = self.head(x, e, act_dtype=self.dtype, use_metal=self.use_metal, pre_mod=head_mod)
        pt, ph, pw = self.patch_size
        x = x.reshape(b, out_f_p, h_p, w_p, pt, ph, pw, self.out_dim)
        x = x.transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, out_f_p * pt, h_p * ph, w_p * pw, self.out_dim)
        return x, new_k_list, new_v_list

    @classmethod
    def from_pretrained(cls, model_dir, dtype=mx.bfloat16, use_metal=True, use_sla=False, sla_topk=0.15):
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            cfg = json.load(f)
        model = cls(
            patch_size=tuple(cfg.get("patch_size", (1, 2, 2))),
            text_len=cfg.get("text_len", 512),
            in_dim=cfg.get("in_dim", 16),
            dim=cfg.get("dim", 1536),
            ffn_dim=cfg.get("ffn_dim", 8960),
            freq_dim=cfg.get("freq_dim", 256),
            text_dim=cfg.get("text_dim", 4096),
            out_dim=cfg.get("out_dim", 16),
            num_heads=cfg.get("num_heads", 12),
            num_layers=cfg.get("num_layers", 30),
            eps=cfg.get("eps", 1e-6),
            dtype=dtype,
            use_metal=use_metal,
            use_sla=use_sla,
            sla_topk=sla_topk,
        )
        raw = mx.load(os.path.join(model_dir, "diffusion_pytorch_model.safetensors"))
        mapped = {}
        for k, v in raw.items():
            if k == "patch_embedding.weight":
                mapped["patch_embedding_weight"] = v.transpose(0, 2, 3, 4, 1).astype(dtype)
            elif k == "patch_embedding.bias":
                mapped["patch_embedding_bias"] = v.astype(dtype)
            elif k.startswith("text_embedding."):
                mapped[k.replace("text_embedding.0.", "text_embedding_0.").replace("text_embedding.2.", "text_embedding_2.")] = v.astype(dtype)
            elif k.startswith("time_embedding."):
                mapped[k.replace("time_embedding.0.", "time_embedding_0.").replace("time_embedding.2.", "time_embedding_2.")] = v.astype(dtype)
            elif k.startswith("time_projection.1."):
                mapped[k.replace("time_projection.1.", "time_projection_1.")] = v.astype(dtype)
            else:
                nk = k.replace(".ffn.0.", ".ffn_0.").replace(".ffn.2.", ".ffn_2.")
                mapped[nk] = v.astype(dtype)
        model.load_weights(list(mapped.items()), strict=True)
        return model

    @classmethod
    def from_mlx_converted(
        cls,
        weights_path,
        cfg,
        timesteps,
        dtype=mx.bfloat16,
        quant_bits=None,
        fuse_qkv=True,
        use_metal=True,
        use_sla=False,
        sla_topk=0.15,
    ):
        model = cls(
            patch_size=tuple(cfg.get("patch_size", (1, 2, 2))),
            text_len=cfg.get("text_len", 512),
            in_dim=cfg.get("in_dim", 16),
            dim=cfg.get("dim", 1536),
            ffn_dim=cfg.get("ffn_dim", 8960),
            freq_dim=cfg.get("freq_dim", 256),
            text_dim=cfg.get("text_dim", 4096),
            out_dim=cfg.get("out_dim", 16),
            num_heads=cfg.get("num_heads", 12),
            num_layers=cfg.get("num_layers", 30),
            eps=cfg.get("eps", 1e-6),
            dtype=dtype,
            use_metal=use_metal,
            use_sla=use_sla,
            sla_topk=sla_topk,
        )
        if fuse_qkv:
            model.fuse_qkv()
        if quant_bits in (4, 8):
            def predicate(path, module):
                if not isinstance(module, nn.Linear):
                    return False
                if not path.startswith("blocks."):
                    return False
                if "cross_attn.k" in path or "cross_attn.v" in path:
                    return False
                return True
            nn.quantize(model, group_size=64, bits=quant_bits, class_predicate=predicate)
        raw = mx.load(weights_path)
        weights = []
        for k, v in raw.items():
            if k.startswith("_cached_kv.") or k.startswith("_cached_time."):
                continue
            weights.append((k, v))
        model.load_weights(weights, strict=False)
        for idx, blk in enumerate(model.blocks):
            ck = raw[f"_cached_kv.{idx}.k"]
            cv = raw[f"_cached_kv.{idx}.v"]
            blk.cross_attn.set_cached_kv(ck, cv)
            blk.cross_attn.k = None
            blk.cross_attn.v = None
            blk.cross_attn.norm_k = None
        model.text_embedding_0 = None
        model.text_embedding_2 = None
        model._context_precomputed = True
        for ti, t_val in enumerate(timesteps):
            e = raw[f"_cached_time.{ti}.e"]
            e0 = raw[f"_cached_time.{ti}.e0"]
            model._cached_time[float(t_val)] = (e, e0)
        return model

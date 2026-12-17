import math
import json
import os
import mlx.core as mx
import mlx.nn as nn
import wan_metal_kernels as wk


def sinusoidal_embedding_1d(dim, position):
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
    args = position[:, None].astype(mx.float32) * freqs[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def build_rope_freqs(max_seq_len, head_dim, offsets=(0, 0, 0), theta=10000.0):
    c = head_dim // 2
    dims = [c - 2 * (c // 3), c // 3, c // 3]
    out_cos, out_sin = [], []
    for d_half, off in zip(dims, offsets):
        d = d_half * 2
        inv_freq = 1.0 / (theta ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
        pos = mx.arange(max_seq_len, dtype=mx.float32) + float(off)
        angles = pos[:, None] * inv_freq[None, :]
        out_cos.append(mx.cos(angles))
        out_sin.append(mx.sin(angles))
    return out_cos, out_sin


def build_rope_table_3d(grid_size, freqs_cos, freqs_sin, time_stride=1):
    f, h, w = grid_size
    c_t = freqs_cos[0].shape[1]
    c_h = freqs_cos[1].shape[1]
    c_w = freqs_cos[2].shape[1]
    d_half = c_t + c_h + c_w
    ft_cos = freqs_cos[0][: f * time_stride : time_stride][:, None, None, :]
    fh_cos = freqs_cos[1][:h][None, :, None, :]
    fw_cos = freqs_cos[2][:w][None, None, :, :]
    cos = mx.concatenate(
        [
            mx.broadcast_to(ft_cos, (f, h, w, c_t)),
            mx.broadcast_to(fh_cos, (f, h, w, c_h)),
            mx.broadcast_to(fw_cos, (f, h, w, c_w)),
        ],
        axis=-1,
    ).reshape(f * h * w, d_half)
    ft_sin = freqs_sin[0][: f * time_stride : time_stride][:, None, None, :]
    fh_sin = freqs_sin[1][:h][None, :, None, :]
    fw_sin = freqs_sin[2][:w][None, None, :, :]
    sin = mx.concatenate(
        [
            mx.broadcast_to(ft_sin, (f, h, w, c_t)),
            mx.broadcast_to(fh_sin, (f, h, w, c_h)),
            mx.broadcast_to(fw_sin, (f, h, w, c_w)),
        ],
        axis=-1,
    ).reshape(f * h * w, d_half)
    return cos, sin


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.bfloat16)

    def __call__(self, x):
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps).astype(x.dtype)


class WanAnimate2KVCache:
    def __init__(self, num_layers):
        self.k = [None] * num_layers
        self.v = [None] * num_layers

    def store(self, idx, k, v):
        self.k[idx] = k
        self.v[idx] = v

    def get(self, idx):
        return self.k[idx], self.v[idx]

    def clear(self):
        self.k = [None] * len(self.k)
        self.v = [None] * len(self.v)


class WanAnimate2SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6, bits=8, group_size=64, sparse_density=0.20):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.to_q = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.to_k = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.to_v = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.to_out = [nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)]
        self.sparse_density = sparse_density

    def __call__(
        self,
        x,
        cos,
        sin,
        grid_size,
        kv_cache,
        layer_idx,
        kv_cache_mode,
        ref_grid_size=None,
    ):
        b, s, _ = x.shape
        q_t = wk.metal_rmsnorm_rope_transpose(self.to_q(x), self.norm_q.weight, cos, sin)
        k_t = wk.metal_rmsnorm_rope_transpose(self.to_k(x), self.norm_k.weight, cos, sin)
        v_t = wk.metal_transpose_heads(self.to_v(x))

        if kv_cache_mode == "extract":
            kv_cache.store(layer_idx, wk.metal_quant_kv_int8(k_t), wk.metal_quant_kv_int8(v_t))
            out = wk.metal_fa2_dual(q_t, k_t, v_t, k_t, v_t, 1, s, 0)
        else:
            (kr_q, kr_s), (vr_q, vr_s) = kv_cache.get(layer_idx)
            f_gen, h_gen, w_gen = grid_size
            hw = h_gen * w_gen
            f_ref = ref_grid_size[0]
            out = wk.metal_fa2_dual_sparse_int8(q_t, k_t, v_t, kr_q, kr_s, vr_q, vr_s, f_gen, hw, f_ref, density=self.sparse_density)

        return self.to_out[0](out)


class WanAnimate2CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6, bits=8, group_size=64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.to_q = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.to_k = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.to_v = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.add_k_proj = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.add_v_proj = nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.norm_added_k = RMSNorm(dim, eps=eps)
        self.to_out = [nn.QuantizedLinear(dim, dim, bias=True, group_size=group_size, bits=bits)]
        self._cached_kv = None

    def precompute_kv(self, context, context_img=None):
        k = wk.metal_rmsnorm_transpose(self.to_k(context), self.norm_k.weight)
        v = wk.metal_transpose_heads(self.to_v(context))
        ki = None
        vi = None
        if context_img is not None:
            ki = wk.metal_rmsnorm_transpose(self.add_k_proj(context_img), self.norm_added_k.weight)
            vi = wk.metal_transpose_heads(self.add_v_proj(context_img))
        self._cached_kv = (k, v, ki, vi)
        return self._cached_kv

    def __call__(self, x, context, context_img=None, use_cache=False):
        b, s, _ = x.shape
        q = wk.metal_rmsnorm_transpose(self.to_q(x), self.norm_q.weight)
        if use_cache and self._cached_kv is not None:
            k, v, ki, vi = self._cached_kv
        else:
            k = wk.metal_rmsnorm_transpose(self.to_k(context), self.norm_k.weight)
            v = wk.metal_transpose_heads(self.to_v(context))
            ki = wk.metal_rmsnorm_transpose(self.add_k_proj(context_img), self.norm_added_k.weight) if context_img is not None else None
            vi = wk.metal_transpose_heads(self.add_v_proj(context_img)) if context_img is not None else None
        out = wk.metal_cross_attn_dual(q, k, v, ki, vi)
        return self.to_out[0](out)


class WanAnimate2Block(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6, refer_stride=1, bits=8, group_size=64):
        super().__init__()
        self.eps = eps
        self.refer_stride = refer_stride
        self.modulation = mx.zeros((1, 6, dim), dtype=mx.bfloat16)
        self.self_attn = WanAnimate2SelfAttention(dim, num_heads, eps=eps, bits=bits, group_size=group_size)
        self.norm3 = nn.LayerNorm(dim, eps=eps, affine=True)
        self.cross_attn = WanAnimate2CrossAttention(dim, num_heads, eps=eps, bits=bits, group_size=group_size)
        self.ffn = [
            nn.QuantizedLinear(dim, ffn_dim, bias=True, group_size=group_size, bits=bits),
            nn.GELU(approx="precise"),
            nn.QuantizedLinear(ffn_dim, dim, bias=True, group_size=group_size, bits=bits),
        ]

    def __call__(
        self,
        x,
        temb,
        context,
        context_img,
        kv_cache,
        layer_idx,
        kv_cache_mode,
        cos,
        sin,
        grid_size,
        ref_grid_size=None,
    ):
        e = self.modulation.astype(mx.float32) + temb.astype(mx.float32)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = mx.split(e, 6, axis=1)
        h = wk.metal_adaln_layernorm(x, scale_msa, shift_msa)
        attn_out = self.self_attn(
            h,
            cos=cos,
            sin=sin,
            grid_size=grid_size,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            kv_cache_mode=kv_cache_mode,
            ref_grid_size=ref_grid_size,
        )
        x, xn = wk.metal_gated_res_ln3(x, attn_out, gate_msa, self.norm3.weight, self.norm3.bias)
        ca = self.cross_attn(xn, context, context_img, use_cache=(kv_cache_mode == "cached"))
        x, h2 = wk.metal_res_adaln(x, ca, c_scale_msa, c_shift_msa)
        ff = self.ffn[2](wk.metal_gelu(self.ffn[0](h2)))
        x = wk.metal_gated_res_add(x, ff, c_gate_msa)
        return x


class MLPProj(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = [
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        ]

    def __call__(self, x):
        for layer in self.proj:
            x = layer(x)
        return x


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.modulation = mx.zeros((1, 2, dim), dtype=mx.bfloat16)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)

    def __call__(self, x, e):
        mod = self.modulation.astype(mx.float32) + e.astype(mx.float32)[:, None, :]
        shift, scale = mx.split(mod, 2, axis=1)
        return self.head(wk.metal_adaln_layernorm(x, scale, shift))


class WanAnimate2Transformer3DModel(nn.Module):
    def __init__(self, config, bits=8, group_size=64, sparse_density=0.20):
        super().__init__()
        self.config = config
        dim = config["dim"]
        ffn_dim = config["ffn_dim"]
        num_heads = config["num_heads"]
        num_layers = config["num_layers"]
        in_dim = config["in_dim"]
        out_dim = config["out_dim"]
        patch_size = tuple(config["patch_size"])
        eps = config.get("eps", 1e-6)
        self.patch_size = patch_size
        self.dim = dim
        self.out_dim = out_dim
        self.freq_dim = config.get("freq_dim", 256)
        self.head_dim = dim // num_heads
        self.refer_offset_t = config.get("refer_offset_t", 1)
        self.refer_offset_h = config.get("refer_offset_h", 0)
        self.refer_offset_w = config.get("refer_offset_w", -1)
        self.refer_stride = config.get("refer_stride", 1)

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.time_embedding = [
            nn.Linear(self.freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        ]
        self.time_projection = [
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        ]
        self.text_embedding = [
            nn.Linear(config.get("text_dim", 4096), dim),
            nn.GELU(approx="precise"),
            nn.Linear(dim, dim),
        ]
        self.img_emb = MLPProj(1280, dim)
        self.blocks = [
            WanAnimate2Block(dim, ffn_dim, num_heads, eps=eps, refer_stride=self.refer_stride, bits=bits, group_size=group_size)
            for _ in range(num_layers)
        ]
        self.head = Head(dim, out_dim, patch_size, eps=eps)
        self._rope_cache = {}
        self._rope_table_cache = {}
        self.set_sparse_density(sparse_density)

    def set_sparse_density(self, density):
        for block in self.blocks:
            block.self_attn.sparse_density = density

    def _get_rope(self, offsets):
        if offsets not in self._rope_cache:
            self._rope_cache[offsets] = build_rope_freqs(1024, self.head_dim, offsets=offsets)
        return self._rope_cache[offsets]

    def _get_rope_table(self, offsets, grid_size, time_stride):
        key = (offsets, grid_size, time_stride)
        if key not in self._rope_table_cache:
            fc, fs = self._get_rope(offsets)
            cos, sin = build_rope_table_3d(grid_size, fc, fs, time_stride)
            mx.eval(cos, sin)
            self._rope_table_cache[key] = (cos, sin)
        return self._rope_table_cache[key]

    def precompute_segment_context(self, encoder_hidden_states, encoder_hidden_states_image):
        ctx = self.text_embedding[2](self.text_embedding[1](self.text_embedding[0](encoder_hidden_states.astype(mx.bfloat16))))
        ctx_img = self.img_emb(encoder_hidden_states_image.astype(mx.bfloat16)) if encoder_hidden_states_image is not None else None
        eval_list = [ctx]
        if ctx_img is not None:
            eval_list.append(ctx_img)
        for block in self.blocks:
            kv_t = block.cross_attn.precompute_kv(ctx, ctx_img)
            eval_list.extend([t for t in kv_t if t is not None])
        mx.eval(*eval_list)

    def load_q8_dir(self, ckpt_dir):
        idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))
        shards = sorted(set(idx["weight_map"].values()))
        weights = {}
        for shard in shards:
            w = mx.load(os.path.join(ckpt_dir, shard))
            for k, v in w.items():
                if k == "patch_embedding.weight" and v.ndim == 5:
                    v = v.transpose(0, 2, 3, 4, 1)
                weights[k] = v
        self.load_weights(list(weights.items()), strict=False)
        mx.eval(self.parameters())

    def __call__(
        self,
        hidden_states,
        condition_latents,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image,
        kv_cache,
        kv_cache_mode,
        ref_grid_size,
    ):
        x = mx.concatenate([hidden_states, condition_latents], axis=0)
        x = x[None, ...].transpose(0, 2, 3, 4, 1)
        x = self.patch_embedding(x)
        _, f, h, w, _ = x.shape
        grid_size = (f, h, w)
        x = x.reshape(1, f * h * w, self.dim)

        ref_offsets = tuple(
            off if off >= 0 else ref_grid_size[axis]
            for axis, off in enumerate((self.refer_offset_t, self.refer_offset_h, self.refer_offset_w))
        )

        t_in = mx.ones_like(timestep) if kv_cache_mode == "extract" else timestep
        te = sinusoidal_embedding_1d(self.freq_dim, t_in).astype(mx.bfloat16)
        temb = self.time_embedding[2](self.time_embedding[1](self.time_embedding[0](te)))
        tproj = self.time_projection[1](self.time_projection[0](temb)).reshape(1, 6, self.dim)

        if kv_cache_mode == "extract":
            ctx = self.text_embedding[2](self.text_embedding[1](self.text_embedding[0](encoder_hidden_states.astype(mx.bfloat16))))
            ctx_img = self.img_emb(encoder_hidden_states_image.astype(mx.bfloat16)) if encoder_hidden_states_image is not None else None
            cos, sin = self._get_rope_table(ref_offsets, grid_size, self.refer_stride)
        else:
            need_ctx = (len(self.blocks) > 0 and self.blocks[0].cross_attn._cached_kv is None)
            if need_ctx:
                ctx = self.text_embedding[2](self.text_embedding[1](self.text_embedding[0](encoder_hidden_states.astype(mx.bfloat16))))
                ctx_img = self.img_emb(encoder_hidden_states_image.astype(mx.bfloat16)) if encoder_hidden_states_image is not None else None
            else:
                ctx = None
                ctx_img = None
            cos, sin = self._get_rope_table((0, 0, 0), grid_size, 1)

        stream_eval = len(self.blocks) > 4
        show_prog = os.environ.get("WAN_PROGRESS") == "1" and stream_eval
        t_prog = __import__("time").time() if show_prog else 0.0
        for idx, block in enumerate(self.blocks):
            x = block(
                x,
                tproj,
                ctx,
                ctx_img,
                kv_cache,
                idx,
                kv_cache_mode,
                cos=cos,
                sin=sin,
                grid_size=grid_size,
                ref_grid_size=ref_grid_size,
            )
            if stream_eval:
                if kv_cache_mode == "extract":
                    mx.eval(x, kv_cache.k[idx], kv_cache.v[idx])
                else:
                    mx.eval(x)
                if show_prog and ((idx + 1) % 10 == 0 or idx == 0):
                    now = __import__("time").time()
                    print(f"    [{kv_cache_mode}] L{idx+1}/{len(self.blocks)} elapsed={now-t_prog:.1f}s active={mx.get_active_memory()/1e9:.2f}GB cache={mx.get_cache_memory()/1e9:.2f}GB", flush=True)

        x = self.head(x, temb)
        pt, ph, pw = self.patch_size
        x = x.reshape(f, h, w, pt, ph, pw, self.out_dim)
        x = x.transpose(6, 0, 3, 1, 4, 2, 5).reshape(self.out_dim, f * pt, h * ph, w * pw)
        return x.astype(mx.float32)

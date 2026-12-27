import argparse
import json
import math
import os
import sys
import numpy as np
import mlx.core as mx
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_pt

from .deformation import MeshDeformation, load_mesh_file, weld
from .metal_kernels import (
    metal_concat_cast,
    metal_gelu_exact,
    metal_head_rmsnorm_transpose,
    metal_layernorm_f32,
    metal_lbs_deform,
    metal_qkv_rmsnorm_rope_transpose,
    metal_qkv_rmsnorm_transpose,
    metal_rasterize_mesh,
    metal_res_layernorm_f32,
    metal_res_layernorm_half_bias_f32,
)
from .models import (
    Coupler,
    Decoupler,
    Dinov2Encoder,
    MotionDiffusionModel,
    TripoSGVAEEncoder,
    _mlx_layernorm_f32,
    _mlx_rmsnorm_f32,
    apply_rope_mlx,
    rope_frequencies,
)


def _metrics(a, b):
    a_np = np.asarray(a, dtype=np.float64).reshape(-1)
    b_np = np.asarray(b, dtype=np.float64).reshape(-1)
    diff = np.abs(a_np - b_np)
    cos = float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np) + 1e-12))
    return float(diff.max()), float(diff.mean()), cos


def _pt_triposg_encoder(st, cfg, q_in, s_in):
    h_n = cfg["num_attention_heads"]
    w_n = cfg["width_encoder"]
    d_n = w_n // h_n
    freqs = (2.0 ** torch.arange(cfg["embed_frequency"], dtype=torch.float32, device=q_in.device))

    def embed(surf):
        x = surf[..., :3]
        emb = (x[..., None].contiguous() * freqs).view(*x.shape[:-1], -1)
        return torch.cat([x, emb.sin(), emb.cos(), surf[..., 3:]], dim=-1)

    def ln(x, prefix, eps=1e-5):
        return F.layer_norm(
            x.float(), (x.shape[-1],), st[f"{prefix}.weight"].float(), st[f"{prefix}.bias"].float(), eps
        )

    def lin(x, prefix):
        b = st.get(f"{prefix}.bias")
        return F.linear(x.float(), st[f"{prefix}.weight"].float(), None if b is None else b.float())

    bsz = q_in.shape[0]
    h = lin(embed(q_in), "encoder.proj_in")
    ctx = lin(embed(s_in), "encoder.proj_in")

    hq = ln(h, "encoder.blocks.0.norm2", 1e-5)
    hkv = ln(ctx, "encoder.blocks.0.attn2.norm_cross", 1e-5)
    q = lin(hq, "encoder.blocks.0.attn2.to_q")
    k = lin(hkv, "encoder.blocks.0.attn2.to_k")
    v = lin(hkv, "encoder.blocks.0.attn2.to_v")
    kv = torch.cat([k, v], dim=-1).view(bsz, -1, h_n, d_n * 2)
    k, v = torch.split(kv, d_n, dim=-1)
    q = q.view(bsz, -1, h_n, d_n).transpose(1, 2)
    k = k.view(bsz, -1, h_n, d_n).transpose(1, 2)
    v = v.view(bsz, -1, h_n, d_n).transpose(1, 2)
    att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, -1, w_n)
    h = h + lin(att, "encoder.blocks.0.attn2.to_out.0")
    h = h + lin(
        F.gelu(lin(ln(h, "encoder.blocks.0.norm3", 1e-5), "encoder.blocks.0.ff.net.0.proj")),
        "encoder.blocks.0.ff.net.2",
    )

    for i in range(cfg["num_layers_encoder"]):
        p = f"encoder.blocks.{i + 1}"
        hx = ln(h, f"{p}.norm1", 1e-5)
        q = lin(hx, f"{p}.attn1.to_q")
        k = lin(hx, f"{p}.attn1.to_k")
        v = lin(hx, f"{p}.attn1.to_v")
        qkv = torch.cat([q, k, v], dim=-1).view(bsz, -1, h_n, d_n * 3)
        q, k, v = torch.split(qkv, d_n, dim=-1)
        q = q.view(bsz, -1, h_n, d_n).transpose(1, 2)
        k = k.view(bsz, -1, h_n, d_n).transpose(1, 2)
        v = v.view(bsz, -1, h_n, d_n).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, -1, w_n)
        h = h + lin(att, f"{p}.attn1.to_out.0")
        h = h + lin(
            F.gelu(lin(ln(h, f"{p}.norm3", 1e-5), f"{p}.ff.net.0.proj")),
            f"{p}.ff.net.2",
        )

    h = ln(h, "encoder.norm_out", 1e-5)
    return lin(h, "quant").chunk(2, dim=-1)[0]


def _pt_two_stream(st, tokens, nodes):
    def ln(x, p, eps=1e-5):
        return F.layer_norm(x.float(), (x.shape[-1],), st[f"{p}.weight"].float(), st[f"{p}.bias"].float(), eps)

    def rms(x, p, eps=1.1920929e-7):
        w = st[f"{p}.weight"].float()
        return x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w

    def lin(x, p):
        b = st.get(f"{p}.bias")
        return F.linear(x.float(), st[f"{p}.weight"].float(), None if b is None else b.float())

    def blk(x, p):
        bsz, n, c = x.shape
        hx = ln(x, f"{p}.norm_attn", 1e-5)
        q, k, v = lin(hx, f"{p}.attn.qkv").reshape(bsz, n, 3, 16, 128).permute(2, 0, 3, 1, 4)
        q, k = rms(q, f"{p}.attn.q_norm"), rms(k, f"{p}.attn.k_norm")
        a = F.scaled_dot_product_attention(q, k, v, scale=1.0).transpose(1, 2).reshape(bsz, n, c)
        x = x + lin(a, f"{p}.attn.proj")
        hm = ln(x, f"{p}.norm_mlp", 1e-5)
        return x + lin(F.gelu(lin(hm, f"{p}.mlp.fc1")), f"{p}.mlp.fc2")

    dev = tokens.device
    ht = lin(tokens, "token_proj_in")
    for i in range(2):
        ht = blk(ht, f"token_blocks.{i}")
    freqs = 2.0 ** torch.arange(8, dtype=torch.float32, device=dev)
    pe = (nodes[..., :3, None] * freqs).view(*nodes.shape[:-1], -1)
    pe = torch.cat([nodes[..., :3], pe.sin(), pe.cos()], dim=-1)
    hn = lin(torch.cat([pe, nodes[..., 3:]], dim=-1), "node_proj_in")
    sidx = torch.arange(128, dtype=torch.float32, device=dev)
    sf = torch.exp(-math.log(10000.0) * sidx / 128.0)
    idx = torch.arange(hn.shape[1], dtype=torch.float32, device=dev)[..., None] * sf
    hn = hn + lin(torch.cat([idx.sin(), idx.cos()], dim=-1), "node_index_embedder.linear")
    for i in range(2):
        hn = blk(hn, f"node_blocks.{i}")
    x = torch.cat([hn, ht], dim=1)
    for i in range(6):
        x = blk(x, f"joint_blocks.{i}")
    return lin(ln(x[:, -ht.shape[1] :], "norm_out", 1e-5), "proj_out")


def _pt_motion_dit(st, nodes, fstep, fidx, vid, ident, nref, rep="mesh"):
    bsz, t_len, k_len, _ = nodes.shape

    def ln(x, p, eps=1e-5):
        return F.layer_norm(x.float(), (x.shape[-1],), st[f"{p}.weight"].float(), st[f"{p}.bias"].float(), eps)

    def rms(x, p, eps=1e-6):
        w = st[f"{p}.weight"].float()
        return x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w

    def lin(x, p):
        b = st.get(f"{p}.bias")
        return F.linear(x.float(), st[f"{p}.weight"].float(), None if b is None else b.float())

    def apply_rope(x, c, s):
        c, s = c[:, None], s[:, None]
        xr, xi = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        xrot = torch.stack([-xi, xr], dim=-1).flatten(-2)
        return x * c + xrot * s

    def attn(x, p, ctx=None, rope=None):
        b = x.shape[0]
        kv = x if ctx is None else ctx
        q = rms(lin(x, f"{p}.to_q").view(b, -1, 16, 128).transpose(1, 2), f"{p}.norm_q")
        k = rms(lin(kv, f"{p}.to_k").view(b, -1, 16, 128).transpose(1, 2), f"{p}.norm_k")
        v = lin(kv, f"{p}.to_v").view(b, -1, 16, 128).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, -1, 2048)
        return lin(o, f"{p}.to_out.0")

    dev = nodes.device
    ident = lin(ident, f"identity_maps.{rep}")
    x = torch.cat([nodes, nref[:, None].expand(-1, t_len, -1, -1)], dim=-1).flatten(0, 1)
    x = lin(x, "node_proj_in")
    sidx = torch.arange(128, dtype=torch.float32, device=dev)
    sf = torch.exp(-math.log(10000.0) * sidx / 128.0)
    ni = torch.arange(k_len, dtype=torch.float32, device=dev)[..., None] * sf
    x = x + lin(torch.cat([ni.sin(), ni.cos()], dim=-1), "node_index_embedder.linear")
    half_d = 1024
    ef = torch.exp(-math.log(10000.0) * torch.arange(half_d, dtype=torch.float32, device=dev) / half_d)
    ta = fstep.flatten()[:, None] * ef[None]
    ft = lin(
        F.gelu(lin(torch.cat([ta.sin(), ta.cos()], dim=-1), "flow_step_embedder.linear_1")),
        "flow_step_embedder.linear_2",
    )
    x = torch.cat([ft[:, None], x], dim=1)
    pos = (fidx - fidx.min(dim=1, keepdim=True).values).flatten().float()
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=dev) / 128.0))
    ph = torch.outer(pos, inv_f)
    rc = ph.cos().repeat_interleave(2, dim=1)[:, None].expand(-1, k_len + 1, -1).reshape(bsz, t_len * (k_len + 1), 128)
    rs = ph.sin().repeat_interleave(2, dim=1)[:, None].expand(-1, k_len + 1, -1).reshape(bsz, t_len * (k_len + 1), 128)
    vflat = vid.flatten(0, 1)
    skips = []
    for l in range(21):
        p = f"blocks.{l}"
        if l > 10:
            sk = skips.pop()
            x = ln(lin(torch.cat([sk, x], dim=-1), f"{p}.skip_linear"), f"{p}.skip_norm")
        hs = ln(x, f"{p}.norm_self").reshape(bsz, t_len * (k_len + 1), 2048)
        x = x + attn(hs, f"{p}.self_attn", rope=(rc, rs)).reshape(bsz * t_len, k_len + 1, 2048)
        x = x + attn(ln(x, f"{p}.norm_video"), f"{p}.video_attn", ctx=vflat)
        x = x + lin(F.gelu(lin(ln(x, f"{p}.norm_ff"), f"{p}.ff.net.0.proj")), f"{p}.ff.net.2")
        hi = ln(x, f"{p}.norm_identity").reshape(bsz, t_len * (k_len + 1), 2048)
        x = x + attn(hi, f"{p}.identity_attn", ctx=ident).reshape(bsz * t_len, k_len + 1, 2048)
        if l < 10:
            skips.append(x)
    return lin(ln(x, "norm_out")[:, -k_len:], "node_proj_out").reshape(bsz, t_len, k_len, 9)


def verify_metal_kernels():
    rng = np.random.default_rng(7)
    x = mx.array(rng.standard_normal((16, 129, 2048)).astype(np.float32))
    y = mx.array(rng.standard_normal((16, 129, 2048)).astype(np.float32))
    w = mx.array(rng.standard_normal((2048,)).astype(np.float32))
    b = mx.array(rng.standard_normal((2048,)).astype(np.float32))

    ln_m = metal_layernorm_f32(x, w, b, eps=1e-5, out_dtype=mx.float32)
    ln_r = _mlx_layernorm_f32(x, w, b, eps=1e-5, out_dtype=mx.float32)
    mx.eval(ln_m, ln_r)
    print("Metal3 FP32 LayerNorm:", _metrics(ln_m, ln_r))

    xr_m, lnr_m = metal_res_layernorm_f32(x, y, w, b, eps=1e-5, out_dtype=mx.float32)
    xr_r = x + y
    lnr_r = _mlx_layernorm_f32(xr_r, w, b, eps=1e-5, out_dtype=mx.float32)
    mx.eval(xr_m, lnr_m, xr_r, lnr_r)
    print("Metal3 Fused Res+LN (x):", _metrics(xr_m, xr_r))
    print("Metal3 Fused Res+LN (ln):", _metrics(lnr_m, lnr_r))

    y_cond = y[8:].astype(mx.float16)
    bias_u = mx.array(rng.standard_normal((2048,)).astype(np.float16))
    xh_m, lnh_m = metal_res_layernorm_half_bias_f32(x, y_cond, bias_u, w, b, eps=1e-5, out_dtype=mx.float16)
    y_full = mx.concatenate([mx.broadcast_to(bias_u[None, None, :], (8, 129, 2048)), y_cond], axis=0)
    xh_r = x + y_full.astype(mx.float32)
    lnh_r = _mlx_layernorm_f32(xh_r, w, b, eps=1e-5, out_dtype=mx.float16)
    mx.eval(xh_m, lnh_m, xh_r, lnh_r)
    print("Metal3 Fused HalfBias Res+LN (x):", _metrics(xh_m, xh_r))
    print("Metal3 Fused HalfBias Res+LN (ln):", _metrics(lnh_m, lnh_r))

    cc_m = metal_concat_cast(x, y, mx.float16)
    cc_r = mx.concatenate([x, y], axis=-1).astype(mx.float16)
    mx.eval(cc_m, cc_r)
    print("Metal3 Fused Concat+Cast:", _metrics(cc_m, cc_r))

    qkv = mx.array(rng.standard_normal((2, 258, 6144)).astype(np.float32))
    wq = mx.array(rng.standard_normal((128,)).astype(np.float32))
    wk = mx.array(rng.standard_normal((128,)).astype(np.float32))
    pos = mx.repeat(mx.arange(2, dtype=mx.float32), 129)
    c, s = rope_frequencies(pos, 128)
    c = mx.broadcast_to(c[None], (2, 258, 128))
    s = mx.broadcast_to(s[None], (2, 258, 128))
    qm, km, vm = metal_qkv_rmsnorm_rope_transpose(qkv, wq, wk, c, s, 16, eps=1e-6, out_dtype=mx.float32)
    qr, kr, vr = mx.split(qkv, 3, axis=-1)
    qr = apply_rope_mlx(_mlx_rmsnorm_f32(qr.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3), wq, 1e-6), c, s)
    kr = apply_rope_mlx(_mlx_rmsnorm_f32(kr.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3), wk, 1e-6), c, s)
    vr = vr.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3)
    mx.eval(qm, km, vm, qr, kr, vr)
    print("Metal3 QKV+RMSNorm+RoPE (Q):", _metrics(qm, qr))
    print("Metal3 QKV+RMSNorm+RoPE (K):", _metrics(km, kr))
    print("Metal3 QKV+RMSNorm+RoPE (V):", _metrics(vm, vr))

    qm2, km2, vm2 = metal_qkv_rmsnorm_transpose(qkv, wq, wk, 16, eps=1.1920929e-7, out_dtype=mx.float32)
    qr2, kr2, vr2 = mx.split(qkv, 3, axis=-1)
    qr2 = _mlx_rmsnorm_f32(qr2.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3), wq, 1.1920929e-7)
    kr2 = _mlx_rmsnorm_f32(kr2.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3), wk, 1.1920929e-7)
    vr2 = vr2.reshape(2, 258, 16, 128).transpose(0, 2, 1, 3)
    mx.eval(qm2, km2, vm2, qr2, kr2, vr2)
    print("Metal3 QKV+RMSNorm (Q):", _metrics(qm2, qr2))

    xh = mx.array(rng.standard_normal((4, 64, 2048)).astype(np.float32))
    hm = metal_head_rmsnorm_transpose(xh, wq, 16, eps=1e-6, out_dtype=mx.float32)
    hr = _mlx_rmsnorm_f32(xh.reshape(4, 64, 16, 128).transpose(0, 2, 1, 3), wq, 1e-6)
    mx.eval(hm, hr)
    print("Metal3 Head RMSNorm+T:", _metrics(hm, hr))

    gx = mx.array(rng.standard_normal((32, 2048)).astype(np.float32) * 3.0)
    gm = metal_gelu_exact(gx, out_dtype=mx.float32)
    gr = mx.array(F.gelu(torch.from_numpy(np.asarray(gx))).numpy())
    mx.eval(gm, gr)
    print("Metal3 Exact GELU Vec4:", _metrics(gm, gr))

    rv = rng.standard_normal((128, 3)).astype(np.float32)
    rj = rng.standard_normal((16, 3)).astype(np.float32)
    idx = rng.integers(0, 16, size=(128, 6)).astype(np.int64)
    wts = rng.random((128, 6)).astype(np.float32)
    wts /= wts.sum(axis=1, keepdims=True)
    rots = np.broadcast_to(np.eye(3, dtype=np.float32)[None, None], (4, 16, 3, 3)).copy()
    pos_j = rj[None] + rng.standard_normal((4, 16, 3)).astype(np.float32) * 0.1
    lbs_m = metal_lbs_deform(
        mx.array(rv), mx.array(idx.astype(np.uint32)), mx.array(wts),
        mx.array(rj), mx.array(rots), mx.array(pos_j),
    )
    mx.eval(lbs_m)
    lbs_r = np.zeros((4, 128, 3), dtype=np.float32)
    for k in range(6):
        j = idx[:, k]
        lbs_r += wts[None, :, k, None] * (np.einsum("tvij,vj->tvi", rots[:, j], rv - rj[j]) + pos_j[:, j])
    print("Metal3 LBS Deform:", _metrics(lbs_m, lbs_r))

    scr = mx.array(np.array([[16.0, 16.0, 2.0], [48.0, 16.0, 2.0], [32.0, 48.0, 2.0]], dtype=np.float32))
    fac = mx.array(np.array([[0, 1, 2]], dtype=np.uint32))
    nrm = mx.array(np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32))
    col = mx.array(np.array([[0.3, 0.6, 0.5]] * 3, dtype=np.float32))
    lgt = mx.array(np.array([0.0, 0.5, 1.0, 0.5, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32))
    img = metal_rasterize_mesh(scr, fac, nrm, col, 64, 64, lgt)
    mx.eval(img)
    cov = float(np.asarray(img)[..., 3].sum())
    print(f"Metal3 Rasterizer covered pixels: {cov:.0f}")


def verify_models(raw_dir, dinov2_dir, triposg_vae_dir):
    rng = np.random.default_rng(42)

    print("=== Verifying MotionDiffusionModel (Optimized FP32 & FP16 vs Upstream PyTorch FP32) ===")
    nodes_np = rng.standard_normal((1, 4, 128, 9)).astype(np.float32)
    fstep_np = np.array([[0.0, 500.0, 500.0, 500.0]], dtype=np.float32)
    fidx_np = np.array([[0, 1, 2, 3]], dtype=np.int32)
    vid_np = rng.standard_normal((1, 4, 257, 1024)).astype(np.float32) * 0.1
    id_np = rng.standard_normal((1, 128, 64)).astype(np.float32) * 0.1
    ref_np = rng.standard_normal((1, 128, 9)).astype(np.float32) * 0.1

    nodes_cfg = mx.array(np.concatenate([nodes_np, nodes_np], axis=0))
    fstep_cfg = mx.array(np.concatenate([fstep_np, fstep_np], axis=0))
    fidx_cfg = mx.array(np.concatenate([fidx_np, fidx_np], axis=0))
    vid_cfg_np = np.concatenate([np.zeros_like(vid_np), vid_np], axis=0)
    id_cfg = mx.array(np.concatenate([id_np, id_np], axis=0))
    ref_cfg = mx.array(np.concatenate([ref_np, ref_np], axis=0))

    mdm_st = load_pt(os.path.join(raw_dir, "motion_diffusion_model", "model.safetensors"))
    with torch.no_grad():
        pt_out = _pt_motion_dit(
            mdm_st,
            torch.from_numpy(np.asarray(nodes_cfg)),
            torch.from_numpy(np.asarray(fstep_cfg)),
            torch.from_numpy(np.asarray(fidx_cfg)),
            torch.from_numpy(vid_cfg_np),
            torch.from_numpy(np.asarray(id_cfg)),
            torch.from_numpy(np.asarray(ref_cfg)),
            "mesh",
        ).numpy()
    del mdm_st

    m_f32 = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(raw_dir, "motion_diffusion_model"), compute_dtype=mx.float32, fuse_qkv=True
    )
    id_kv = m_f32.precompute_identity_kv(mx.array(id_np), "mesh", compute_dtype=mx.float32, use_metal=True)
    vid_kv = m_f32.precompute_video_kv(mx.array(vid_np), compute_dtype=mx.float32, use_metal=True)
    rope_c = m_f32.precompute_rope(mx.array(fidx_np), 128, b=2)
    mx.eval(id_kv, vid_kv, rope_c)
    out_f32_opt = m_f32(
        nodes_cfg, fstep_cfg, fidx_cfg, None, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.float32, use_metal=True,
        cached_video_kv=vid_kv, cached_identity_kv=id_kv, uncond_zero_half=True, cached_rope=rope_c,
    )
    mx.eval(out_f32_opt)
    print("MotionDiT MLX FP32 (Opt Metal3+KVCache+Dedup0) vs PyTorch FP32:", _metrics(out_f32_opt, pt_out))
    del m_f32

    m_f16 = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(raw_dir, "motion_diffusion_model"), compute_dtype=mx.float16, fuse_qkv=True
    )
    id_kv_h = m_f16.precompute_identity_kv(mx.array(id_np), "mesh", compute_dtype=mx.float16, use_metal=True)
    vid_kv_h = m_f16.precompute_video_kv(mx.array(vid_np), compute_dtype=mx.float16, use_metal=True)
    rope_h = m_f16.precompute_rope(mx.array(fidx_np), 128, b=2)
    mx.eval(id_kv_h, vid_kv_h, rope_h)
    out_f16_opt = m_f16(
        nodes_cfg, fstep_cfg, fidx_cfg, None, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.float16, use_metal=True,
        cached_video_kv=vid_kv_h, cached_identity_kv=id_kv_h, uncond_zero_half=True, cached_rope=rope_h,
    )
    mx.eval(out_f16_opt)
    print("MotionDiT MLX FP16 (Opt Metal3+KVCache+Dedup0) vs PyTorch FP32:", _metrics(out_f16_opt, pt_out))
    del m_f16

    print("=== Verifying Decoupler (mesh) vs Upstream PyTorch FP32 ===")
    lat_np = rng.standard_normal((1, 256, 64)).astype(np.float32) * 0.2
    nd_np = rng.standard_normal((1, 128, 9)).astype(np.float32) * 0.2
    dec_st = load_pt(os.path.join(raw_dir, "mesh", "decoupler", "model.safetensors"))
    with torch.no_grad():
        pt_dec = _pt_two_stream(dec_st, torch.from_numpy(lat_np), torch.from_numpy(nd_np)).numpy()
    del dec_st
    dec_f32 = Decoupler.from_raw_safetensors(os.path.join(raw_dir, "mesh", "decoupler"), compute_dtype=mx.float32)
    dec_m = dec_f32(mx.array(lat_np), mx.array(nd_np), compute_dtype=mx.float32, use_metal=True)
    mx.eval(dec_m)
    print("Decoupler MLX FP32 vs PyTorch FP32:", _metrics(dec_m, pt_dec))
    del dec_f32

    dec_f16 = Decoupler.from_raw_safetensors(os.path.join(raw_dir, "mesh", "decoupler"), compute_dtype=mx.float16)
    dec_h = dec_f16(mx.array(lat_np), mx.array(nd_np), compute_dtype=mx.float16, use_metal=True)
    mx.eval(dec_h)
    print("Decoupler MLX FP16 vs PyTorch FP32:", _metrics(dec_h, pt_dec))
    del dec_f16

    if dinov2_dir and os.path.isdir(dinov2_dir):
        print("=== Verifying DINOv2-Large vs HuggingFace PyTorch FP32 ===")
        from transformers import Dinov2Model
        pix_nchw = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
        pix_nhwc = np.transpose(pix_nchw, (0, 2, 3, 1))
        d_pt = Dinov2Model.from_pretrained(dinov2_dir).eval()
        with torch.no_grad():
            out_d_pt = d_pt(torch.from_numpy(pix_nchw)).last_hidden_state.numpy()
        del d_pt
        d_f32 = Dinov2Encoder.from_pretrained(dinov2_dir, compute_dtype=mx.float32)
        out_d_f32 = d_f32(mx.array(pix_nhwc), compute_dtype=mx.float32, use_metal=True)
        mx.eval(out_d_f32)
        print("DINOv2-Large MLX FP32 vs PyTorch FP32:", _metrics(out_d_f32, out_d_pt))
        del d_f32
        d_f16 = Dinov2Encoder.from_pretrained(dinov2_dir, compute_dtype=mx.float16)
        out_d_f16 = d_f16(mx.array(pix_nhwc), compute_dtype=mx.float16, use_metal=True)
        mx.eval(out_d_f16)
        print("DINOv2-Large MLX FP16 vs PyTorch FP32:", _metrics(out_d_f16, out_d_pt))
        del d_f16

    if triposg_vae_dir and os.path.isdir(triposg_vae_dir):
        print("=== Verifying TripoSG VAE Encoder vs Upstream PyTorch TripoSG FP32 ===")
        with open(os.path.join(triposg_vae_dir, "config.json"), "r") as f:
            vcfg = json.load(f)
        vst = load_pt(os.path.join(triposg_vae_dir, "diffusion_pytorch_model.safetensors"))
        q_s = rng.standard_normal((1, 256, 6)).astype(np.float32) * 0.5
        s_s = rng.standard_normal((1, 1024, 6)).astype(np.float32) * 0.5
        with torch.no_grad():
            pt_vae = _pt_triposg_encoder(vst, vcfg, torch.from_numpy(q_s), torch.from_numpy(s_s)).numpy()
        del vst
        vae_f32 = TripoSGVAEEncoder.from_pretrained(triposg_vae_dir, compute_dtype=mx.float32)
        v_m = vae_f32(mx.array(q_s), mx.array(s_s), compute_dtype=mx.float32, use_metal=True)
        mx.eval(v_m)
        print("TripoSG VAE Encoder MLX FP32 vs PyTorch TripoSG FP32:", _metrics(v_m, pt_vae))
        del vae_f32


def main():
    ap = argparse.ArgumentParser(description="Verify numerical parity of ActionMeshV2 MLX + Metal 3 port")
    ap.add_argument("--raw_dir", type=str, default=None)
    ap.add_argument("--dinov2_dir", type=str, default=None)
    ap.add_argument("--triposg_vae_dir", type=str, default=None)
    args = ap.parse_args()
    verify_metal_kernels()
    if args.raw_dir:
        verify_models(args.raw_dir, args.dinov2_dir, args.triposg_vae_dir)


if __name__ == "__main__":
    main()

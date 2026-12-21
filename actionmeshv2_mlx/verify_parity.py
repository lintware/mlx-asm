import argparse
import os
import sys
import numpy as np
import mlx.core as mx
import torch
import torch.nn.functional as F

from .metal_kernels import (
    metal_gelu_exact,
    metal_head_rmsnorm_transpose,
    metal_layernorm_f32,
    metal_lbs_deform,
    metal_qkv_rmsnorm_rope_transpose,
    metal_qkv_rmsnorm_transpose,
    metal_rasterize_mesh,
    metal_res_layernorm_f32,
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
    print("Metal3 Exact GELU:", _metrics(gm, gr))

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


def verify_models(raw_dir, dinov2_dir, triposg_vae_dir, upstream_repo):
    if upstream_repo and upstream_repo not in sys.path:
        sys.path.insert(0, upstream_repo)

    rng = np.random.default_rng(42)

    print("=== Verifying MotionDiffusionModel (FP32 exact + KV-Cache + Uncond Bypass + BF16 + Q8) ===")
    nodes_np = rng.standard_normal((1, 4, 128, 9)).astype(np.float32)
    fstep_np = np.array([[0.0, 500.0, 500.0, 500.0]], dtype=np.float32)
    fidx_np = np.array([[0, 1, 2, 3]], dtype=np.int32)
    vid_np = rng.standard_normal((1, 4, 257, 1024)).astype(np.float32) * 0.1
    id_np = rng.standard_normal((1, 128, 64)).astype(np.float32) * 0.1
    ref_np = rng.standard_normal((1, 128, 9)).astype(np.float32) * 0.1

    nodes_cfg = mx.array(np.concatenate([nodes_np, nodes_np], axis=0))
    fstep_cfg = mx.array(np.concatenate([fstep_np, fstep_np], axis=0))
    fidx_cfg = mx.array(np.concatenate([fidx_np, fidx_np], axis=0))
    vid_cfg = mx.array(np.concatenate([np.zeros_like(vid_np), vid_np], axis=0))
    id_cfg = mx.array(np.concatenate([id_np, id_np], axis=0))
    ref_cfg = mx.array(np.concatenate([ref_np, ref_np], axis=0))

    m_f32 = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(raw_dir, "motion_diffusion_model"), compute_dtype=mx.float32, fuse_qkv=True
    )
    out_uncached = m_f32(
        nodes_cfg, fstep_cfg, fidx_cfg, vid_cfg, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.float32, use_metal=False,
    )
    mx.eval(out_uncached)

    id_kv = m_f32.precompute_identity_kv(mx.array(id_np), "mesh", compute_dtype=mx.float32, use_metal=True)
    vid_kv = m_f32.precompute_video_kv(mx.array(vid_np), compute_dtype=mx.float32, use_metal=True)
    mx.eval(id_kv, vid_kv)
    out_cached_metal = m_f32(
        nodes_cfg, fstep_cfg, fidx_cfg, None, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.float32, use_metal=True,
        cached_video_kv=vid_kv, cached_identity_kv=id_kv, uncond_zero_half=True,
    )
    mx.eval(out_cached_metal)
    print("MotionDiT FP32 Metal3+KVCache+UncondBypass vs Uncached MLX:", _metrics(out_cached_metal, out_uncached))

    if upstream_repo:
        from actionmeshv2.models.motion_diffusion import MotionDiffusionModel as PTMDM
        pt_m = PTMDM.load(os.path.join(raw_dir, "motion_diffusion_model"), "cpu")
        with torch.no_grad():
            pt_out = pt_m(
                torch.from_numpy(np.asarray(nodes_cfg)),
                torch.from_numpy(np.asarray(fstep_cfg)),
                torch.from_numpy(np.asarray(fidx_cfg)),
                torch.from_numpy(np.asarray(vid_cfg)),
                torch.from_numpy(np.asarray(id_cfg)),
                torch.from_numpy(np.asarray(ref_cfg)),
                "mesh",
            ).numpy()
        print("MotionDiT MLX FP32 Metal3+Cached vs Upstream PyTorch FP32:", _metrics(out_cached_metal, pt_out))
        del pt_m

    del m_f32

    m_bf16 = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(raw_dir, "motion_diffusion_model"), compute_dtype=mx.bfloat16, fuse_qkv=True
    )
    id_kv_b = m_bf16.precompute_identity_kv(mx.array(id_np), "mesh", compute_dtype=mx.bfloat16, use_metal=True)
    vid_kv_b = m_bf16.precompute_video_kv(mx.array(vid_np), compute_dtype=mx.bfloat16, use_metal=True)
    out_bf16 = m_bf16(
        nodes_cfg, fstep_cfg, fidx_cfg, None, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.bfloat16, use_metal=True,
        cached_video_kv=vid_kv_b, cached_identity_kv=id_kv_b, uncond_zero_half=True,
    )
    mx.eval(out_bf16)
    print("MotionDiT MLX BF16 vs FP32:", _metrics(out_bf16, out_uncached))

    m_bf16.quantize_blocks(bits=8, group_size=64)
    mx.eval(m_bf16.parameters())
    id_kv_q = m_bf16.precompute_identity_kv(mx.array(id_np), "mesh", compute_dtype=mx.bfloat16, use_metal=True)
    vid_kv_q = m_bf16.precompute_video_kv(mx.array(vid_np), compute_dtype=mx.bfloat16, use_metal=True)
    out_q8 = m_bf16(
        nodes_cfg, fstep_cfg, fidx_cfg, None, id_cfg, ref_cfg, "mesh",
        compute_dtype=mx.bfloat16, use_metal=True,
        cached_video_kv=vid_kv_q, cached_identity_kv=id_kv_q, uncond_zero_half=True,
    )
    mx.eval(out_q8)
    print("MotionDiT MLX Q8 vs FP32:", _metrics(out_q8, out_uncached))
    del m_bf16

    print("=== Verifying Decoupler (mesh) ===")
    lat_np = rng.standard_normal((1, 256, 64)).astype(np.float32) * 0.2
    nd_np = rng.standard_normal((1, 128, 9)).astype(np.float32) * 0.2
    dec_f32 = Decoupler.from_raw_safetensors(os.path.join(raw_dir, "mesh", "decoupler"), compute_dtype=mx.float32)
    dec_m = dec_f32(mx.array(lat_np), mx.array(nd_np), compute_dtype=mx.float32, use_metal=True)
    dec_r = dec_f32(mx.array(lat_np), mx.array(nd_np), compute_dtype=mx.float32, use_metal=False)
    mx.eval(dec_m, dec_r)
    print("Decoupler Metal3 vs MLX FP32:", _metrics(dec_m, dec_r))
    if upstream_repo:
        from actionmeshv2.models.factorization import Decoupler as PTDec
        pt_dec = PTDec.load(os.path.join(raw_dir, "mesh", "decoupler"), "cpu")
        with torch.no_grad():
            pt_dec_out = pt_dec(torch.from_numpy(lat_np), torch.from_numpy(nd_np)).numpy()
        print("Decoupler MLX FP32 vs Upstream PyTorch FP32:", _metrics(dec_m, pt_dec_out))
        del pt_dec
    del dec_f32

    print("=== Verifying Coupler (mesh) ===")
    cid_np = rng.standard_normal((1, 256, 64)).astype(np.float32) * 0.2
    cnd_np = rng.standard_normal((1, 2, 128, 9)).astype(np.float32) * 0.2
    cpl_f32 = Coupler.from_raw_safetensors(os.path.join(raw_dir, "mesh", "coupler"), compute_dtype=mx.float32)
    cpl_m = cpl_f32(mx.array(cid_np), mx.array(cnd_np), compute_dtype=mx.float32, use_metal=True)
    mx.eval(cpl_m)
    if upstream_repo:
        from actionmeshv2.models.factorization import Coupler as PTCpl
        pt_cpl = PTCpl.load(os.path.join(raw_dir, "mesh", "coupler"), "cpu")
        with torch.no_grad():
            pt_cpl_out = pt_cpl(torch.from_numpy(cid_np), torch.from_numpy(cnd_np)).numpy()
        print("Coupler MLX FP32 vs Upstream PyTorch FP32:", _metrics(cpl_m, pt_cpl_out))
        del pt_cpl
    del cpl_f32

    if dinov2_dir and os.path.isdir(dinov2_dir):
        print("=== Verifying DINOv2-Large ===")
        from transformers import Dinov2Model
        pix_nchw = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
        pix_nhwc = np.transpose(pix_nchw, (0, 2, 3, 1))
        d_mlx = Dinov2Encoder.from_pretrained(dinov2_dir, compute_dtype=mx.float32)
        out_d_mlx = d_mlx(mx.array(pix_nhwc), compute_dtype=mx.float32, use_metal=True)
        mx.eval(out_d_mlx)
        d_pt = Dinov2Model.from_pretrained(dinov2_dir).eval()
        with torch.no_grad():
            out_d_pt = d_pt(torch.from_numpy(pix_nchw)).last_hidden_state.numpy()
        print("DINOv2-Large MLX FP32 vs HF PyTorch FP32:", _metrics(out_d_mlx, out_d_pt))
        del d_mlx, d_pt

    if triposg_vae_dir and os.path.isdir(triposg_vae_dir):
        print("=== Verifying TripoSG VAE Encoder ===")
        q_s = rng.standard_normal((1, 256, 6)).astype(np.float32) * 0.5
        s_s = rng.standard_normal((1, 1024, 6)).astype(np.float32) * 0.5
        vae = TripoSGVAEEncoder.from_pretrained(triposg_vae_dir, compute_dtype=mx.float32)
        v_m = vae(mx.array(q_s), mx.array(s_s), compute_dtype=mx.float32, use_metal=True)
        v_r = vae(mx.array(q_s), mx.array(s_s), compute_dtype=mx.float32, use_metal=False)
        mx.eval(v_m, v_r)
        print("TripoSG VAE Encoder Metal3 vs MLX FP32:", _metrics(v_m, v_r))


def main():
    ap = argparse.ArgumentParser(description="Verify numerical parity of ActionMeshV2 MLX + Metal 3 port")
    ap.add_argument("--raw_dir", type=str, default=None)
    ap.add_argument("--dinov2_dir", type=str, default=None)
    ap.add_argument("--triposg_vae_dir", type=str, default=None)
    ap.add_argument("--upstream_repo", type=str, default=None)
    args = ap.parse_args()
    verify_metal_kernels()
    if args.raw_dir:
        verify_models(args.raw_dir, args.dinov2_dir, args.triposg_vae_dir, args.upstream_repo)


if __name__ == "__main__":
    main()

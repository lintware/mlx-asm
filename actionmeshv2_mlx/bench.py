import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from .models import Decoupler, FlowSampler, MotionDiffusionModel


def _bench_window(model, compute_dtype, use_metal, use_kv_cache, use_uncond_bypass, num_steps=15, trials=3):
    b = 1
    t = 16
    k = 128
    rng = np.random.default_rng(42)
    vid = mx.array(rng.standard_normal((b, t, 257, 1024)).astype(np.float32))
    identity = mx.array(rng.standard_normal((b, 2048, 64)).astype(np.float32))
    ref = mx.array(rng.standard_normal((b, k, 9)).astype(np.float32))
    noise = mx.array(rng.standard_normal((b, t, k, 9)).astype(np.float32))
    known = mx.array((np.arange(t) == 0)[None])
    pinned = mx.zeros((b, t), dtype=mx.bool_)
    known_vals = mx.zeros((b, t, k, 9), dtype=mx.float32)
    fidx = mx.broadcast_to(mx.arange(t, dtype=mx.int32)[None], (2, t))
    ref_cfg = mx.broadcast_to(ref, (2, k, 9))
    id_cfg = mx.broadcast_to(identity, (2, 2048, 64))
    vid_cfg = mx.concatenate([mx.zeros_like(vid), vid], axis=0)
    sampler = FlowSampler(num_steps=num_steps, shift=3.0, guidance_scale=1.4)

    def run_once():
        t0 = time.perf_counter()
        cached_id = None
        cached_vid = None
        if use_kv_cache:
            cached_id = model.precompute_identity_kv(identity, "mesh", compute_dtype=compute_dtype, use_metal=use_metal)
            cached_vid = model.precompute_video_kv(vid, compute_dtype=compute_dtype, use_metal=use_metal)
            mx.eval(cached_id, cached_vid)
        bypass = use_kv_cache and use_uncond_bypass

        def vfn(x_cfg, fs_cfg):
            return model(
                x_cfg,
                fs_cfg,
                fidx,
                None if bypass else vid_cfg,
                id_cfg,
                ref_cfg,
                "mesh",
                compute_dtype=compute_dtype,
                use_metal=use_metal,
                cached_video_kv=cached_vid if bypass else None,
                cached_identity_kv=cached_id,
                uncond_zero_half=bypass,
            )

        out = sampler.sample(vfn, noise, known, known_vals, pinned)
        mx.eval(out)
        return time.perf_counter() - t0

    run_once()
    mx.reset_peak_memory()
    times = [run_once() for _ in range(trials)]
    peak_gb = mx.get_peak_memory() / (1024.0 ** 3)
    med = float(np.median(times))
    return {
        "median_s": med,
        "min_s": float(np.min(times)),
        "ms_per_step": med * 1000.0 / num_steps,
        "fps_window16": t / med,
        "peak_gb": peak_gb,
        "trials_s": [round(x, 4) for x in times],
    }


def bench_pytorch_mps(raw_dir, upstream_repo, num_steps=15):
    import sys
    import torch
    if upstream_repo and upstream_repo not in sys.path:
        sys.path.insert(0, upstream_repo)
    from actionmeshv2.models.flow import FlowSampler as PTSampler
    from actionmeshv2.models.motion_diffusion import MotionDiffusionModel as PTMDM

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PTMDM.load(os.path.join(raw_dir, "motion_diffusion_model"), dev)
    rng = np.random.default_rng(42)
    vid = torch.from_numpy(rng.standard_normal((1, 16, 257, 1024)).astype(np.float32)).to(dev)
    identity = torch.from_numpy(rng.standard_normal((1, 2048, 64)).astype(np.float32)).to(dev)
    ref = torch.from_numpy(rng.standard_normal((1, 128, 9)).astype(np.float32)).to(dev)
    noise = torch.from_numpy(rng.standard_normal((1, 16, 128, 9)).astype(np.float32)).to(dev)
    known = (torch.arange(16, device=dev) == 0)[None]
    pinned = torch.zeros((1, 16), dtype=torch.bool, device=dev)
    known_vals = torch.zeros((1, 16, 128, 9), dtype=torch.float32, device=dev)
    fidx = torch.arange(16, device=dev)[None]
    sampler = PTSampler(num_steps=num_steps, shift=3.0, guidance_scale=1.4)

    def vfn(x, fs, v):
        n = x.shape[0]
        return model(
            x, fs, fidx.expand(n, -1), v, identity.expand(n, -1, -1), ref.expand(n, -1, -1), "mesh"
        )

    with torch.no_grad():
        _ = sampler.sample(vfn, noise, vid, known, known_vals, pinned, progress=False)
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        _ = sampler.sample(vfn, noise, vid, known, known_vals, pinned, progress=False)
        if dev.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
    del model
    if dev.type == "mps":
        torch.mps.empty_cache()
    return {
        "device": str(dev),
        "median_s": dt,
        "ms_per_step": dt * 1000.0 / num_steps,
        "fps_window16": 16.0 / dt,
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark ActionMeshV2 MLX + Metal 3 on Apple Silicon")
    ap.add_argument("--raw_dir", type=str, required=True)
    ap.add_argument("--mlx_bf16_dir", type=str, default=None)
    ap.add_argument("--mlx_q8_dir", type=str, default=None)
    ap.add_argument("--upstream_repo", type=str, default=None)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--skip_pt", action="store_true")
    ap.add_argument("--out_json", type=str, default=None)
    args = ap.parse_args()

    results = {"device": str(mx.device_info())}
    print("Device:", mx.device_info())

    if not args.skip_pt and args.upstream_repo:
        r_pt = bench_pytorch_mps(args.raw_dir, args.upstream_repo)
        results["pytorch_mps_fp32"] = r_pt
        print("PyTorch MPS FP32:", r_pt)

    m_f32 = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.float32, fuse_qkv=False
    )
    r_f32 = _bench_window(m_f32, mx.float32, use_metal=False, use_kv_cache=False, use_uncond_bypass=False, trials=2)
    results["mlx_fp32_baseline"] = r_f32
    print("MLX FP32 baseline (unfused, uncached):", r_f32)
    del m_f32

    if args.mlx_bf16_dir and os.path.isdir(args.mlx_bf16_dir):
        t_ld = time.perf_counter()
        m_bf16 = MotionDiffusionModel.from_mlx_safetensors(
            os.path.join(args.mlx_bf16_dir, "motion_diffusion_model", "config.json"),
            os.path.join(args.mlx_bf16_dir, "motion_diffusion_model", "model.safetensors"),
            quant_bits=None,
            fused_qkv=True,
        )
        load_bf16_s = time.perf_counter() - t_ld
    else:
        t_ld = time.perf_counter()
        m_bf16 = MotionDiffusionModel.from_raw_safetensors(
            os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.bfloat16, fuse_qkv=True
        )
        load_bf16_s = time.perf_counter() - t_ld

    r_bf16_nocache = _bench_window(m_bf16, mx.bfloat16, use_metal=False, use_kv_cache=False, use_uncond_bypass=False, trials=args.trials)
    results["mlx_bf16_fused_qkv"] = r_bf16_nocache
    print("MLX BF16 fused QKV (no Metal3, no cache):", r_bf16_nocache)

    r_bf16_opt = _bench_window(m_bf16, mx.bfloat16, use_metal=True, use_kv_cache=True, use_uncond_bypass=True, trials=args.trials)
    r_bf16_opt["load_s"] = load_bf16_s
    results["mlx_bf16_metal3_kvcache_bypass"] = r_bf16_opt
    print("MLX BF16 + Metal3 + KVCache + UncondBypass:", r_bf16_opt)
    del m_bf16

    if args.mlx_q8_dir and os.path.isdir(args.mlx_q8_dir):
        t_ld = time.perf_counter()
        m_q8 = MotionDiffusionModel.from_mlx_safetensors(
            os.path.join(args.mlx_q8_dir, "motion_diffusion_model", "config.json"),
            os.path.join(args.mlx_q8_dir, "motion_diffusion_model", "model.safetensors"),
            quant_bits=8,
            fused_qkv=True,
        )
        load_q8_s = time.perf_counter() - t_ld
    else:
        t_ld = time.perf_counter()
        m_q8 = MotionDiffusionModel.from_raw_safetensors(
            os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.bfloat16, fuse_qkv=True, quant_bits=8
        )
        load_q8_s = time.perf_counter() - t_ld

    r_q8_opt = _bench_window(m_q8, mx.bfloat16, use_metal=True, use_kv_cache=True, use_uncond_bypass=True, trials=args.trials)
    r_q8_opt["load_s"] = load_q8_s
    results["mlx_q8_metal3_kvcache_bypass"] = r_q8_opt
    print("MLX Q8 + Metal3 + KVCache + UncondBypass:", r_q8_opt)
    del m_q8

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

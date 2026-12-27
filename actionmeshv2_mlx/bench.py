import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from .models import FlowSampler, MotionDiffusionModel


def _make_inputs():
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
    mx.eval(vid, identity, ref, noise, known, pinned, known_vals, fidx, ref_cfg, id_cfg, vid_cfg)
    return vid, identity, ref, noise, known, pinned, known_vals, fidx, ref_cfg, id_cfg, vid_cfg


def _run_window_once(model, inputs, compute_dtype, use_metal, use_kv_cache, use_uncond_bypass, num_steps=15):
    vid, identity, ref, noise, known, pinned, known_vals, fidx, ref_cfg, id_cfg, vid_cfg = inputs
    sampler = FlowSampler(num_steps=num_steps, shift=3.0, guidance_scale=1.4)
    t0 = time.perf_counter()
    cached_id = None
    cached_vid = None
    cached_rope = None
    if use_kv_cache:
        cached_id = model.precompute_identity_kv(identity, "mesh", compute_dtype=compute_dtype, use_metal=use_metal)
        cached_vid = model.precompute_video_kv(vid, compute_dtype=compute_dtype, use_metal=use_metal)
        cached_rope = model.precompute_rope(fidx[:1], 128, b=2)
        mx.eval(cached_id, cached_vid, cached_rope)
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
            cached_rope=cached_rope,
        )

    out = sampler.sample(vfn, noise, known, known_vals, pinned)
    mx.eval(out)
    return time.perf_counter() - t0, out


def _bench_window(model, inputs, compute_dtype, use_metal, use_kv_cache, use_uncond_bypass, num_steps=15, trials=5):
    _, _ = _run_window_once(model, inputs, compute_dtype, use_metal, use_kv_cache, use_uncond_bypass, num_steps)
    mx.reset_peak_memory()
    times = []
    out_ref = None
    for _ in range(trials):
        dt, out_ref = _run_window_once(model, inputs, compute_dtype, use_metal, use_kv_cache, use_uncond_bypass, num_steps)
        times.append(dt)
    peak_gb = mx.get_peak_memory() / (1024.0 ** 3)
    med = float(np.median(times))
    return {
        "trials": trials,
        "median_s": round(med, 4),
        "min_s": round(float(np.min(times)), 4),
        "max_s": round(float(np.max(times)), 4),
        "ms_per_step": round(med * 1000.0 / num_steps, 2),
        "fps_window16": round(16.0 / med, 3),
        "peak_gb": round(peak_gb, 3),
        "trials_s": [round(x, 4) for x in times],
    }, out_ref


def main():
    ap = argparse.ArgumentParser(description="Benchmark ActionMeshV2 MLX + Metal 3 full precision on Apple Silicon")
    ap.add_argument("--raw_dir", type=str, required=True)
    ap.add_argument("--mlx_fp16_dir", type=str, default=None)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out_json", type=str, default=None)
    args = ap.parse_args()

    inputs = _make_inputs()
    results = {"device": str(mx.device_info())}
    print("Device:", mx.device_info(), flush=True)

    m_f32_base = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.float32, fuse_qkv=False
    )
    r_f32_base, out_f32_base = _bench_window(
        m_f32_base, inputs, mx.float32, use_metal=False, use_kv_cache=False, use_uncond_bypass=False, trials=min(3, args.trials)
    )
    results["mlx_fp32_baseline"] = r_f32_base
    print("MLX FP32 baseline (unfused, uncached):", r_f32_base, flush=True)
    del m_f32_base

    t_ld = time.perf_counter()
    m_f32_opt = MotionDiffusionModel.from_raw_safetensors(
        os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.float32, fuse_qkv=True
    )
    load_f32_s = time.perf_counter() - t_ld

    if args.mlx_fp16_dir and os.path.isdir(args.mlx_fp16_dir):
        t_ld = time.perf_counter()
        m_f16_opt = MotionDiffusionModel.from_mlx_safetensors(
            os.path.join(args.mlx_fp16_dir, "motion_diffusion_model", "config.json"),
            os.path.join(args.mlx_fp16_dir, "motion_diffusion_model", "model.safetensors"),
            quant_bits=None,
            fused_qkv=True,
        )
        load_f16_s = time.perf_counter() - t_ld
    else:
        t_ld = time.perf_counter()
        m_f16_opt = MotionDiffusionModel.from_raw_safetensors(
            os.path.join(args.raw_dir, "motion_diffusion_model"), compute_dtype=mx.float16, fuse_qkv=True
        )
        load_f16_s = time.perf_counter() - t_ld

    _, _ = _run_window_once(m_f32_opt, inputs, mx.float32, True, True, True)
    _, _ = _run_window_once(m_f16_opt, inputs, mx.float16, True, True, True)

    times_f32 = []
    times_f16 = []
    out_f32_opt = None
    out_f16_opt = None
    for _ in range(args.trials):
        dt32, out_f32_opt = _run_window_once(m_f32_opt, inputs, mx.float32, True, True, True)
        times_f32.append(dt32)
        dt16, out_f16_opt = _run_window_once(m_f16_opt, inputs, mx.float16, True, True, True)
        times_f16.append(dt16)

    mx.reset_peak_memory()
    _, _ = _run_window_once(m_f32_opt, inputs, mx.float32, True, True, True)
    peak_f32 = mx.get_peak_memory() / (1024.0 ** 3)

    del m_f32_opt
    mx.reset_peak_memory()
    _, _ = _run_window_once(m_f16_opt, inputs, mx.float16, True, True, True)
    peak_f16 = mx.get_peak_memory() / (1024.0 ** 3)
    del m_f16_opt

    med32 = float(np.median(times_f32))
    med16 = float(np.median(times_f16))
    d32 = np.abs(np.asarray(out_f32_opt) - np.asarray(out_f32_base))
    d16 = np.abs(np.asarray(out_f16_opt) - np.asarray(out_f32_base))

    results["mlx_fp32_optimized"] = {
        "trials": args.trials,
        "load_s": round(load_f32_s, 3),
        "median_s": round(med32, 4),
        "min_s": round(float(np.min(times_f32)), 4),
        "max_s": round(float(np.max(times_f32)), 4),
        "ms_per_step": round(med32 * 1000.0 / 15, 2),
        "fps_window16": round(16.0 / med32, 3),
        "peak_gb": round(peak_f32, 3),
        "max_abs_err_vs_fp32_base": round(float(d32.max()), 6),
        "mean_abs_err_vs_fp32_base": round(float(d32.mean()), 6),
        "trials_s": [round(x, 4) for x in times_f32],
    }
    results["mlx_fp16_optimized"] = {
        "trials": args.trials,
        "load_s": round(load_f16_s, 3),
        "median_s": round(med16, 4),
        "min_s": round(float(np.min(times_f16)), 4),
        "max_s": round(float(np.max(times_f16)), 4),
        "ms_per_step": round(med16 * 1000.0 / 15, 2),
        "fps_window16": round(16.0 / med16, 3),
        "peak_gb": round(peak_f16, 3),
        "max_abs_err_vs_fp32_base": round(float(d16.max()), 6),
        "mean_abs_err_vs_fp32_base": round(float(d16.mean()), 6),
        "trials_s": [round(x, 4) for x in times_f16],
    }
    print("MLX FP32 optimized:", results["mlx_fp32_optimized"], flush=True)
    print("MLX FP16 optimized:", results["mlx_fp16_optimized"], flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

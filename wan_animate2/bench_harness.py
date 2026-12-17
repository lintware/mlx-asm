import json, os, sys, time
import numpy as np
import mlx.core as mx

sys.path.insert(0, "/Users/hcserver/wan-animate2-mlx")
from wan_animate2_mlx import WanAnimate2Transformer3DModel, WanAnimate2KVCache

BASE = "/Users/hcserver/wan-animate2-mlx"
REF_PATH = os.path.join(BASE, "baseline_ref.npz")
NUM_BENCH_LAYERS = 2

def load_bench_model():
    cfg = json.load(open(os.path.join(BASE, "hf_model/transformer/config.json")))
    cfg_small = dict(cfg)
    cfg_small["num_layers"] = NUM_BENCH_LAYERS
    model = WanAnimate2Transformer3DModel(cfg_small, bits=8, group_size=64)
    idx = json.load(open(os.path.join(BASE, "ckpt_mlx_q8/model.safetensors.index.json")))
    prefixes = tuple(f"blocks.{i}." for i in range(NUM_BENCH_LAYERS))
    need_shards = set()
    for k, sh in idx["weight_map"].items():
        if not k.startswith("blocks.") or k.startswith(prefixes):
            need_shards.add(sh)
    weights = {}
    for sh in sorted(need_shards):
        w = mx.load(os.path.join(BASE, "ckpt_mlx_q8", sh))
        for k, v in w.items():
            if not k.startswith("blocks.") or k.startswith(prefixes):
                if k == "patch_embedding.weight" and v.ndim == 5:
                    v = v.transpose(0, 2, 3, 4, 1)
                weights[k] = v
    model.load_weights(list(weights.items()), strict=False)
    if hasattr(model, "prepare_optimized"):
        model.prepare_optimized()
    mx.eval(model.parameters())
    return model

def make_inputs():
    rng = np.random.default_rng(1234)
    f_ref, lat_h, lat_w = 21, 104, 60
    f_gen = 22
    driving_lat = mx.array(rng.standard_normal((16, f_ref, lat_h, lat_w)).astype(np.float32), dtype=mx.bfloat16)
    driving_cond = mx.array(rng.standard_normal((20, f_ref, lat_h, lat_w)).astype(np.float32), dtype=mx.bfloat16)
    gen_lat = mx.array(rng.standard_normal((16, f_gen, lat_h, lat_w)).astype(np.float32), dtype=mx.bfloat16)
    gen_cond = mx.array(rng.standard_normal((20, f_gen, lat_h, lat_w)).astype(np.float32), dtype=mx.bfloat16)
    pe = np.load(os.path.join(BASE, "prompt_embeds.npz"))
    p_emb = mx.array(pe["prompt_embeds"][None, ...], dtype=mx.bfloat16)
    p_ref = mx.array(pe["prompt_ref_embeds"][None, ...], dtype=mx.bfloat16)
    img_clip = mx.array(rng.standard_normal((1, 257, 1280)).astype(np.float32), dtype=mx.bfloat16)
    cond_clip = mx.array(rng.standard_normal((1, 257, 1280)).astype(np.float32), dtype=mx.bfloat16)
    t_ext = mx.array([1000.0])
    t_den = mx.array([750.0])
    ref_grid = (f_ref, lat_h // 2, lat_w // 2)
    mx.eval(driving_lat, driving_cond, gen_lat, gen_cond, p_emb, p_ref, img_clip, cond_clip, t_ext, t_den)
    return driving_lat, driving_cond, gen_lat, gen_cond, p_emb, p_ref, img_clip, cond_clip, t_ext, t_den, ref_grid

def main():
    save_ref = "--save-ref" in sys.argv
    model = load_bench_model()
    driving_lat, driving_cond, gen_lat, gen_cond, p_emb, p_ref, img_clip, cond_clip, t_ext, t_den, ref_grid = make_inputs()
    kv = WanAnimate2KVCache(NUM_BENCH_LAYERS)

    if hasattr(model, "precompute_segment_context"):
        model.precompute_segment_context(p_emb, img_clip)

    mx.reset_peak_memory()
    out_ext = model(driving_lat, driving_cond, t_ext, p_ref, cond_clip, kv, "extract", ref_grid)
    mx.eval(out_ext, kv.k, kv.v)
    ext_times = []
    for _ in range(3):
        kv.clear()
        t0 = time.perf_counter()
        out_ext = model(driving_lat, driving_cond, t_ext, p_ref, cond_clip, kv, "extract", ref_grid)
        mx.eval(out_ext, kv.k, kv.v)
        ext_times.append((time.perf_counter() - t0) * 1000.0)

    out = model(gen_lat, gen_cond, t_den, p_emb, img_clip, kv, "cached", ref_grid)
    mx.eval(out)
    mx.reset_peak_memory()
    cached_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = model(gen_lat, gen_cond, t_den, p_emb, img_clip, kv, "cached", ref_grid)
        mx.eval(out)
        cached_times.append((time.perf_counter() - t0) * 1000.0)

    peak_gb = mx.get_peak_memory() / 1e9
    out_np = np.array(out, dtype=np.float32)

    if save_ref:
        np.savez(REF_PATH, out=out_np)

    cos_sim = 1.0
    rel_l2 = 0.0
    max_err = 0.0
    if os.path.exists(REF_PATH):
        ref = np.load(REF_PATH)["out"]
        diff = out_np - ref
        max_err = float(np.max(np.abs(diff)))
        rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))
        cos_sim = float(np.dot(out_np.ravel(), ref.ravel()) / (np.linalg.norm(out_np) * np.linalg.norm(ref) + 1e-12))

    ext_med = float(np.median(ext_times))
    cac_med = float(np.median(cached_times))
    print(json.dumps({
        "layers": NUM_BENCH_LAYERS,
        "extract_total_ms": round(ext_med, 2),
        "extract_per_layer_ms": round(ext_med / NUM_BENCH_LAYERS, 2),
        "cached_total_ms": round(cac_med, 2),
        "cached_per_layer_ms": round(cac_med / NUM_BENCH_LAYERS, 2),
        "cached_range_ms": [round(min(cached_times), 2), round(max(cached_times), 2)],
        "est_40L_step_s": round((cac_med / NUM_BENCH_LAYERS) * 40 / 1000.0, 2),
        "peak_gb": round(peak_gb, 3),
        "cos_sim": round(cos_sim, 6),
        "rel_l2": round(rel_l2, 6),
        "max_err": round(max_err, 5),
        "finite": bool(np.isfinite(out_np).all()),
    }))

if __name__ == "__main__":
    main()

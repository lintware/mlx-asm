import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .model import WanModel
from .pipeline import _quantize_dit_blocks, _resolve_dtype
from .vae import WanVAE


def _flatten_params(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_params(v, key))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            key = f"{prefix}.{i}" if prefix else str(i)
            out.update(_flatten_params(v, key))
    elif isinstance(tree, mx.array):
        out[prefix] = tree
    return out


def _export_dit(model_dir, context, timesteps, dtype, quant_bits, out_path):
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    model = WanModel.from_pretrained(model_dir, dtype=dtype, use_metal=True, use_sla=False)
    model.fuse_qkv()
    model.precompute_context(context)
    if quant_bits in (4, 8):
        _quantize_dit_blocks(model, bits=quant_bits)

    tensors = _flatten_params(model.parameters())
    for k in list(tensors.keys()):
        if k.startswith("text_embedding_") or ".cross_attn.k." in k or ".cross_attn.v." in k or ".cross_attn.norm_k." in k:
            del tensors[k]

    for idx, blk in enumerate(model.blocks):
        ck, cv = blk.cross_attn._cached_kv
        tensors[f"_cached_kv.{idx}.k"] = ck
        tensors[f"_cached_kv.{idx}.v"] = cv

    for ti, t_val in enumerate(timesteps):
        e, e0 = model.compute_time_embed(t_val)
        tensors[f"_cached_time.{ti}.e"] = e
        tensors[f"_cached_time.{ti}.e0"] = e0

    mx.eval(tensors)
    mx.save_safetensors(out_path, tensors)
    return cfg


def convert_checkpoint(ckpt_dir, out_dir, dtype_name="bfloat16", quant_bits=None, context_path=None):
    os.makedirs(out_dir, exist_ok=True)
    dtype = _resolve_dtype(dtype_name)
    if context_path is None:
        context_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "replace.npz")
    ctx_np = np.load(context_path)["context"]
    context = mx.array(ctx_np).astype(dtype)

    t0 = time.perf_counter()
    vae = WanVAE(z_dim=16, dtype=dtype, use_metal=True)
    vae.load_pytorch_weights(os.path.join(ckpt_dir, "Wan2.1_VAE.pth"))
    vae_tensors = _flatten_params(vae.parameters())
    mx.eval(vae_tensors)
    mx.save_safetensors(os.path.join(out_dir, "vae.safetensors"), vae_tensors)
    t_vae = time.perf_counter() - t0

    t1 = time.perf_counter()
    high_cfg = _export_dit(
        os.path.join(ckpt_dir, "high_noise_model"),
        context,
        (1000.0, 937.5),
        dtype,
        quant_bits,
        os.path.join(out_dir, "high_noise.safetensors"),
    )
    t_high = time.perf_counter() - t1

    t2 = time.perf_counter()
    low_cfg = _export_dit(
        os.path.join(ckpt_dir, "low_noise_model"),
        context,
        (833.3333, 625.0),
        dtype,
        quant_bits,
        os.path.join(out_dir, "low_noise.safetensors"),
    )
    t_low = time.perf_counter() - t2

    manifest = {
        "format": "loxi_mlx_v1",
        "dtype": dtype_name,
        "quant_bits": quant_bits,
        "fuse_qkv": True,
        "context_precomputed": True,
        "high_timesteps": [1000.0, 937.5],
        "low_timesteps": [833.3333, 625.0],
        "high_config": high_cfg,
        "low_config": low_cfg,
    }
    with open(os.path.join(out_dir, "mlx_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"CONVERTED {out_dir} dtype={dtype_name} quant={quant_bits} "
        f"(vae={t_vae:.2f}s high={t_high:.2f}s low={t_low:.2f}s total={time.perf_counter()-t0:.2f}s)"
    )


def main():
    ap = argparse.ArgumentParser(description="Convert Soul-AILab/Loxi-Edit checkpoint to native MLX safetensors")
    ap.add_argument("--ckpt_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quant", type=int, default=None, choices=[4, 8])
    ap.add_argument("--context", type=str, default=None)
    args = ap.parse_args()
    convert_checkpoint(args.ckpt_dir, args.out_dir, dtype_name=args.dtype, quant_bits=args.quant, context_path=args.context)


if __name__ == "__main__":
    main()

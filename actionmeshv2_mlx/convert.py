import argparse
import json
import os
import shutil
import time
import mlx.core as mx

from .models import Coupler, Decoupler, MotionDiffusionModel
from .pipeline import resolve_dtype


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


def _save_submodel(model, src_cfg, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy2(src_cfg, os.path.join(dst_dir, "config.json"))
    tensors = _flatten_params(model.parameters())
    mx.eval(tensors)
    mx.save_safetensors(os.path.join(dst_dir, "model.safetensors"), tensors)
    return os.path.getsize(os.path.join(dst_dir, "model.safetensors"))


def convert_actionmeshv2(raw_dir, out_dir, dtype_name="bfloat16", quant_bits=None, representations=("mesh",)):
    os.makedirs(out_dir, exist_ok=True)
    compute_dtype = resolve_dtype(dtype_name)
    t0 = time.perf_counter()
    sizes = {}

    m_src = os.path.join(raw_dir, "motion_diffusion_model")
    m_model = MotionDiffusionModel.from_raw_safetensors(
        m_src, compute_dtype=compute_dtype, fuse_qkv=True, quant_bits=quant_bits
    )
    sizes["motion_diffusion_model"] = _save_submodel(
        m_model,
        os.path.join(m_src, "config.json"),
        os.path.join(out_dir, "motion_diffusion_model"),
    )
    del m_model

    for rep in representations:
        for role, cls in (("decoupler", Decoupler), ("coupler", Coupler)):
            src_sub = os.path.join(raw_dir, rep, role)
            if not os.path.isfile(os.path.join(src_sub, "model.safetensors")):
                continue
            sub_model = cls.from_raw_safetensors(
                src_sub, compute_dtype=compute_dtype, quant_bits=quant_bits
            )
            sizes[f"{rep}/{role}"] = _save_submodel(
                sub_model,
                os.path.join(src_sub, "config.json"),
                os.path.join(out_dir, rep, role),
            )
            del sub_model

    for extra in ("LICENSE.txt", "config.json"):
        src_f = os.path.join(raw_dir, extra)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, os.path.join(out_dir, extra))

    manifest = {
        "format": "actionmeshv2_mlx_v1",
        "source": "facebook/ActionMeshV2",
        "license": "fair-noncommercial-research-license",
        "dtype": dtype_name,
        "quant_bits": quant_bits,
        "group_size": 64 if quant_bits in (4, 8) else None,
        "fuse_qkv": True,
        "representations": list(representations),
        "sizes_bytes": sizes,
    }
    with open(os.path.join(out_dir, "mlx_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    elapsed = time.perf_counter() - t0
    total_gb = sum(sizes.values()) / (1024.0 ** 3)
    print(f"CONVERTED {out_dir} dtype={dtype_name} quant={quant_bits} total={total_gb:.2f}GB elapsed={elapsed:.2f}s")
    for k, v in sizes.items():
        print(f"  {k}: {v / (1024.0 ** 2):.1f} MB")


def main():
    ap = argparse.ArgumentParser(description="Convert facebook/ActionMeshV2 to native MLX safetensors")
    ap.add_argument("--raw_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quant", type=int, default=None, choices=[4, 8])
    ap.add_argument("--representations", type=str, default="mesh")
    args = ap.parse_args()
    reps = tuple(x.strip() for x in args.representations.split(",") if x.strip())
    convert_actionmeshv2(args.raw_dir, args.out_dir, dtype_name=args.dtype, quant_bits=args.quant, representations=reps)


if __name__ == "__main__":
    main()

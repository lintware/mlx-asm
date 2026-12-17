import argparse
import json
import time
import mlx.core as mx

from .pipeline import LoxiEditPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Loxi-Edit native MLX + Metal inference")
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--video", type=str, required=True, help="Driving video path")
    parser.add_argument("--image", type=str, required=True, help="Reference character image path")
    parser.add_argument("--output", type=str, default=None, help="Output MP4 path")
    parser.add_argument("--context", type=str, default=None, help="Path to replace.npz")
    parser.add_argument("--height", type=int, default=832, help="Output panel height (multiple of 16)")
    parser.add_argument("--width", type=int, default=480, help="Output panel width (multiple of 16)")
    parser.add_argument("--max-chunks", type=int, default=None, help="Maximum latent chunks to generate")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--quant", type=int, default=None, choices=[4, 8], help="Optional MLX affine weight quantization bits")
    parser.add_argument("--no-fuse-qkv", action="store_true", help="Disable fused QKV projection")
    parser.add_argument("--no-metal-kernels", action="store_true", help="Use pure MLX ops instead of custom Metal kernels")
    parser.add_argument("--sla", action="store_true", help="Enable SLA keep-ref reserve sparse attention")
    parser.add_argument("--sla-topk", type=float, default=0.15, help="SLA non-ref top-k block ratio")
    parser.add_argument("--no-side-by-side", action="store_true", help="Write edited frames only")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio pass-through")
    parser.add_argument("--seed", type=int, default=43, help="Random seed")
    parser.add_argument("--dura-print", action="store_true", help="Print per-chunk timings")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON metrics path")
    return parser.parse_args()


def main():
    args = parse_args()
    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    pipe = LoxiEditPipeline(
        ckpt_dir=args.ckpt_dir,
        context_path=args.context,
        dtype=args.dtype,
        quant_bits=args.quant,
        fuse_qkv=not args.no_fuse_qkv,
        use_metal=not args.no_metal_kernels,
        use_sla=args.sla,
        sla_topk=args.sla_topk,
    )
    load_s = time.perf_counter() - t_load0
    res = pipe.run_video(
        video_path=args.video,
        image_path=args.image,
        output_path=args.output,
        height=args.height,
        width=args.width,
        max_chunks=args.max_chunks,
        seed=args.seed,
        side_by_side=not args.no_side_by_side,
        keep_audio=not args.no_audio,
        dura_print=args.dura_print,
    )
    res["load_s"] = load_s
    res["dtype"] = args.dtype
    res["quant_bits"] = args.quant
    res["use_metal"] = not args.no_metal_kernels
    res["use_sla"] = args.sla
    res["height"] = args.height
    res["width"] = args.width
    print(
        f"DONE chunks={res['chunks']} frames={res['frames']} "
        f"steady_fps={res['steady_fps']:.2f} ms/frame={res['steady_ms_per_frame']:.1f} "
        f"chunk_ms={res['steady_chunk_ms']:.1f} (enc={res['steady_encode_ms']:.1f} "
        f"dit={res['steady_dit_ms']:.1f} dec={res['steady_decode_ms']:.1f}) "
        f"peak_mem={res['peak_memory_gb']:.2f}GB load={load_s:.2f}s"
    )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

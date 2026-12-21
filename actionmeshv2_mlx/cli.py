import argparse
import os
import time
import numpy as np

from .pipeline import (
    ActionMeshV2Config,
    ActionMeshV2MLX,
    crop_frames_square,
    load_frames,
    on_white,
    video_fps,
)
from .renderer import compose_showcase_mp4, render_mesh_sequence_metal


def main():
    ap = argparse.ArgumentParser(description="Run ActionMeshV2 on Apple Silicon with MLX + Metal 3")
    ap.add_argument("--input", type=str, required=True, help="Input video file or frames directory")
    ap.add_argument("--asset", type=str, required=True, help="Input 3D mesh file (.glb or .obj)")
    ap.add_argument("--output", type=str, required=True, help="Output directory")
    ap.add_argument("--weights_dir", type=str, required=True, help="ActionMeshV2 weights directory (raw or MLX)")
    ap.add_argument("--dinov2_dir", type=str, required=True, help="DINOv2-Large weights directory")
    ap.add_argument("--triposg_vae_dir", type=str, required=True, help="TripoSG VAE weights directory")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quant", type=int, default=None, choices=[4, 8])
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--azimuth", type=float, default=0.0)
    ap.add_argument("--elevation", type=float, default=10.0)
    ap.add_argument("--orbit", type=float, default=60.0)
    ap.add_argument("--render_mp4", type=str, default=None)
    ap.add_argument("--render_size", type=int, default=512)
    ap.add_argument("--title", type=str, default="ActionMeshV2 on Apple Silicon (mlx-asm)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_frames = load_frames(args.input, args.start_frame, args.stride, args.max_frames)
    frames = crop_frames_square(raw_frames)
    fps = args.fps or (video_fps(args.input) / float(args.stride))

    cfg = ActionMeshV2Config(
        dtype=args.dtype,
        quant_bits=args.quant,
        num_steps=args.steps,
        seed=args.seed,
    )
    pipe = ActionMeshV2MLX(args.weights_dir, args.dinov2_dir, args.triposg_vae_dir, config=cfg)
    load_s = pipe.load_models()
    print(f"Loaded models in {load_s:.2f}s (frames={len(frames)}, fps={fps:.1f})")

    anim = pipe.animate_mesh(frames, args.asset)
    anim.save(args.output, fps=fps)
    t = anim.timings
    print(
        f"DONE total={t['total_s']:.2f}s factorize={t['factorize_s']:.2f}s "
        f"dinov2={t['dinov2_s']:.2f}s motion={t['motion_diffusion_s']:.2f}s "
        f"deform={t['deform_s']:.2f}s"
    )

    if args.render_mp4:
        t_r = time.perf_counter()
        front = render_mesh_sequence_metal(
            anim.vertices,
            anim.mesh.faces,
            width=args.render_size,
            height=args.render_size,
            azimuth_deg=args.azimuth,
            elevation_deg=args.elevation,
            orbit_deg=0.0,
            vertex_colors=anim.mesh.vertex_colors,
            node_positions=anim.node_positions,
        )
        orbit = render_mesh_sequence_metal(
            anim.vertices,
            anim.mesh.faces,
            width=args.render_size,
            height=args.render_size,
            azimuth_deg=args.azimuth - 30.0,
            elevation_deg=args.elevation + 8.0,
            orbit_deg=args.orbit,
            vertex_colors=anim.mesh.vertex_colors,
        )
        inp_rgb = [np.asarray(on_white(f)) for f in frames]
        motion_fps = len(frames) / max(t["motion_diffusion_s"], 1e-6)
        sub = (
            f"Apple M3 Ultra | {len(frames)} frames | Motion DiT: {t['motion_diffusion_s']:.2f}s "
            f"({motion_fps:.1f} fps) | Total 4D: {t['total_s']:.2f}s | Metal 3 Rasterizer"
        )
        compose_showcase_mp4(inp_rgb, front, orbit, args.render_mp4, fps=fps, title=args.title, subtitle=sub)
        print(f"Rendered showcase MP4 to {args.render_mp4} in {time.perf_counter() - t_r:.2f}s")


if __name__ == "__main__":
    main()

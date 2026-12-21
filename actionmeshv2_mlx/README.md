# ActionMeshV2 Native Apple Silicon Port (MLX + Metal 3)

Native Apple Silicon port of [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) (`arXiv:2612.29558`, self-supervised 3D shape factorization for long 4D generation) built on MLX and bare-metal Metal 3 compute kernels under `mlx-asm`.

## Architecture and Optimization Mapping

| Upstream NVIDIA / CUDA Component | Apple Silicon Port (`actionmeshv2_mlx/`) |
|---|---|
| PyTorch CUDA `MotionDiffusionModel` (21-layer U-Net DiT, FP32, 6.49 GB) | Native MLX `MotionDiffusionModel` in FP16 / BF16 (`3.16 GB`) or Q8 (`1.75 GB`) with FP32 residual stream and norms |
| Separate `to_q`, `to_k`, `to_v` + RMSNorm + RoPE + transpose (11 ops/layer) | Pre-fused QKV GEMM + single-dispatch Metal 3 `amv2_qkv_rmsnorm_rope_transpose` (`metal_kernels.py`) |
| Separate residual add + `FP32LayerNorm` (4x/layer) | Fused Metal 3 `amv2_res_layernorm_f32` keeping residual in FP32 while emitting compute dtype |
| Recomputed `video_attn` K/V on every flow step + zero-video CFG branch | Precomputed window `video_attn` K/V cached across all 15 flow steps + exact zero-video unconditional bypass (`to_out.bias` fast path, zero numerical error) |
| Recomputed `identity_attn` K/V across every flow step and window | Asset-level cached `identity_attn` K/V + single-read packed CFG query attention |
| `Decoupler` / `Coupler` two-stream transformers (`scale=1.0`) | Native MLX + fused Metal 3 `amv2_qkv_rmsnorm_transpose` (`514 MB` each in Q8, `964 MB` in FP16/BF16) |
| HuggingFace `Dinov2Model` + `TripoSGVAEModel` encoder | Zero-torch native MLX `Dinov2Encoder` + `TripoSGVAEEncoder` |
| PyTorch `Skinning.deform` + `trimesh` | Zero-trimesh GLB I/O + SciPy float64 ARAP Cholesky solver + GPU Metal 3 `amv2_lbs_deform` |
| CUDA PyTorch3D / Blender renderer | Bare-metal 2-pass atomic Z-buffer Metal 3 triangle rasterizer (`amv2_raster_depth` + `amv2_raster_shade`) + `ffmpeg` showcase composer |

## Numerical Parity (Apple M3 Ultra vs FP32 Reference)

Verified via `python -m actionmeshv2_mlx.verify_parity` on real `facebook/ActionMeshV2`, `facebook/dinov2-large`, and `VAST-AI/TripoSG` weights:

| Component | Max Abs Error | Mean Abs Error | Cosine Similarity |
|---|---:|---:|---:|
| Metal 3 FP32 LayerNorm vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Fused Residual + FP32 LayerNorm vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Fused QKV + RMSNorm + RoPE + Transpose vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Exact GELU vs PyTorch `F.gelu` | 0.000000 | 0.000000 | 1.000000 |
| Metal 3 LBS Vertex Skinning vs NumPy | 0.000000 | 0.000000 | 1.000000 |
| MotionDiT FP32 (Metal 3 + KV-Cache + Uncond Bypass) vs Uncached MLX | 0.000002 | 0.000000 | 1.000000 |
| MotionDiT MLX FP16 (Metal 3 + KV-Cache + Uncond Bypass) vs FP32 | 0.000916 | 0.000132 | 1.000000 |
| MotionDiT MLX BF16 (Metal 3 + KV-Cache + Uncond Bypass) vs FP32 | 0.007689 | 0.001062 | 0.999999 |
| MotionDiT MLX Q8 (Metal 3 + KV-Cache + Uncond Bypass) vs FP32 | 0.015939 | 0.002857 | 0.999993 |
| Decoupler (mesh) Metal 3 vs MLX FP32 | 0.000054 | 0.000003 | 1.000000 |
| DINOv2-Large MLX FP32 vs HuggingFace PyTorch FP32 | 0.007950 | 0.000020 | 1.000000 |
| TripoSG VAE Encoder Metal 3 vs MLX FP32 | 0.000003 | 0.000000 | 1.000000 |

## Verified Benchmarks (Apple Mac Studio M3 Ultra, 60-Core GPU, 96 GB Unified RAM)

### 16-Frame Window Motion Diffusion (15 Rectified-Flow Steps, CFG batch=2, median of 3 trials)

| Configuration | Window (16f) | ms / step | Window FPS | Peak Metal RAM | Load Time | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| MLX FP32 baseline (unfused, uncached) | 18.84 s | 1,255.9 | 0.85 | 7.95 GB | - | 1.00x |
| MLX BF16 + fused QKV (no Metal 3, uncached) | 17.48 s | 1,165.0 | 0.92 | 4.82 GB | - | 1.08x |
| **MLX FP16 + Metal 3 + KV-Cache + Uncond Bypass** | **13.70 s** | **913.5** | **1.17** | **5.53 GB** | **0.52 s** | **1.37x** |
| **MLX BF16 + Metal 3 + KV-Cache + Uncond Bypass** | **13.70 s** | **913.5** | **1.17** | **5.34 GB** | **0.52 s** | **1.37x** |
| **MLX Q8 + Metal 3 + KV-Cache + Uncond Bypass** | **13.96 s** | **930.7** | **1.15** | **4.15 GB** | **0.32 s** | **1.35x** |

### End-to-End 4D Mesh Animation (46 Frames, 3 Windows, Real Asset)

| Run | Total 4D Time | Load | Factorize (12 copies) | DINOv2-Large | Motion DiT | ARAP + Metal 3 LBS | Metal 3 3-Panel MP4 Render |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kangaroo 46f (MLX BF16, 4.97 GB) | 53.31 s | 0.54 s | 2.02 s | 1.03 s | 47.87 s | 2.38 s | 1.41 s |
| **Kangaroo 46f (MLX Q8, 2.71 GB)** | **47.21 s** | **0.30 s** | **1.99 s** | **0.96 s** | **41.89 s** | **2.36 s** | **1.33 s** |

## Quick Start

Convert raw `facebook/ActionMeshV2` weights to native MLX FP16, BF16, or Q8 safetensors:

```bash
python -m actionmeshv2_mlx.convert \
  --raw_dir /path/to/ActionMeshV2 \
  --out_dir /path/to/actionmeshv2_mlx_q8 \
  --dtype bfloat16 \
  --quant 8 \
  --representations mesh
```

Animate a 3D mesh from a video and render a 3-panel Metal 3 showcase MP4:

```bash
python -m actionmeshv2_mlx.cli \
  --input frames_or_video.mp4 \
  --asset mesh.glb \
  --output output/ \
  --weights_dir /path/to/actionmeshv2_mlx_q8 \
  --dinov2_dir /path/to/dinov2-large \
  --triposg_vae_dir /path/to/TripoSG/vae \
  --dtype bfloat16 --quant 8 \
  --render_mp4 output/showcase.mp4
```

## License and Attribution

The code in `actionmeshv2_mlx/` is an independent Apple Silicon MLX/Metal 3 implementation. Pretrained weights are derived from [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) (Remy Sabathier, David Novotny, Niloy J. Mitra, Tom Monnier, Meta Reality Labs, 2026) and remain subject to Meta's **FAIR Noncommercial Research License** (`LICENSE.txt`).

# ActionMeshV2 Native Apple Silicon Port (MLX + Metal 3)

Native Apple Silicon port of [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) (`arXiv:2612.29558`, self-supervised 3D shape factorization for long 4D generation) built on MLX and bare-metal Metal 3 compute kernels under `mlx-asm`.

## Architecture and Optimization Mapping

| Upstream NVIDIA / CUDA Component | Apple Silicon Port (`actionmeshv2_mlx/`) |
|---|---|
| PyTorch CUDA `MotionDiffusionModel` (21-layer U-Net DiT, FP32, 6.49 GB) | Native MLX `MotionDiffusionModel` in unquantized FP16 (`3.16 GB`, default) or pure FP32 (`6.49 GB`) with FP32 residual stream, norms, embeddings, and FlowSampler |
| Separate `to_q`, `to_k`, `to_v` + RMSNorm + RoPE + transpose (11 ops/layer) | Pre-fused QKV GEMM + single-dispatch Metal 3 `amv2_qkv_rmsnorm_rope_transpose` (`metal_kernels.py`) + window-level cached RoPE tables |
| Separate residual add + `FP32LayerNorm` (4x/layer) + skip concat/cast | Fused Metal 3 `amv2_res_layernorm_f32`, `amv2_res_layernorm_half_bias_f32` (zero-concat unconditional CFG residual), `amv2_concat_cast`, and 4-wide vectorized `amv2_gelu_exact_vec4` |
| Recomputed `video_attn` K/V on every flow step + full `B=2` CFG Layer 0 | Precomputed window `video_attn` K/V cached across all 15 flow steps + exact zero-video unconditional bypass + Layer-0 `B=1` CFG deduplication |
| Recomputed `identity_attn` K/V across every flow step and window | Asset-level cached `identity_attn` K/V + zero-copy direct CFG query packing into `(1, H, B*N, D)` |
| `Decoupler` / `Coupler` two-stream transformers (`scale=1.0`) | Native MLX + fused Metal 3 `amv2_qkv_rmsnorm_transpose` (`964 MB` each in FP16) |
| HuggingFace `Dinov2Model` + `TripoSGVAEModel` encoder | Zero-torch native MLX `Dinov2Encoder` + exact FP32 `TripoSGVAEEncoder` with load-time head-first QKV/KV unscrambling matching `TripoSGAttnProcessor2_0` |
| PyTorch `Skinning.deform` + `trimesh` | Zero-trimesh GLB I/O + sparse CSR float64 ARAP Cholesky solver + GPU Metal 3 `amv2_lbs_deform` |
| CUDA PyTorch3D / Blender renderer | Bare-metal 2-pass atomic Z-buffer Metal 3 triangle rasterizer (`amv2_raster_depth` + `amv2_raster_shade`) + `ffmpeg` showcase composer |

## Numerical Parity (Apple M3 Ultra vs Upstream PyTorch FP32 Reference)

Verified via `python -m actionmeshv2_mlx.verify_parity` on real `facebook/ActionMeshV2`, `facebook/dinov2-large`, and `VAST-AI/TripoSG` weights:

| Component | Max Abs Error | Mean Abs Error | Cosine Similarity |
|---|---:|---:|---:|
| Metal 3 FP32 LayerNorm vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Fused Residual + FP32 LayerNorm vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Fused Half-Bias Res + FP32 LN (x) vs MLX | 0.000000 | 0.000000 | 1.000000 |
| Metal 3 Fused Concat + Cast vs MLX | 0.000000 | 0.000000 | 1.000000 |
| Metal 3 Fused QKV + RMSNorm + RoPE + Transpose vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 Exact GELU Vec4 vs PyTorch `F.gelu` | 0.000000 | 0.000000 | 1.000000 |
| Metal 3 LBS Vertex Skinning vs NumPy | 0.000000 | 0.000000 | 1.000000 |
| TripoSG VAE Encoder MLX FP32 vs PyTorch TripoSG FP32 | 0.000003 | 0.000000 | 1.000000 |
| Decoupler (mesh) MLX FP32 vs PyTorch FP32 | 0.000091 | 0.000005 | 1.000000 |
| DINOv2-Large MLX FP32 vs HF PyTorch FP32 | 0.000089 | 0.000007 | 1.000000 |
| MotionDiT MLX FP32 (Opt Metal 3 + KV-Cache + Dedup0) vs PyTorch FP32 | 0.000005 | 0.000001 | 1.000000 |
| MotionDiT MLX FP16 (Opt Metal 3 + KV-Cache + Dedup0) vs PyTorch FP32 | 0.000916 | 0.000132 | 1.000000 |

End-to-end 46-frame 4D mesh animation parity on Kangaroo (3 windows, 45 flow steps, 128 nodes, 4,010 vertices):
- Optimized MLX FP16 vs Optimized MLX FP32: **0.00180** max / **0.00024** mean node L2 diff, **0.00178** max / **0.00025** mean vertex L2 diff.
- Window 0 vs Upstream PyTorch MPS FP32: **0.00068** mean node L2 diff (FP32) and **0.00086** mean node L2 diff (FP16).

## Verified Benchmarks (Apple Mac Studio M3 Ultra, 60-Core GPU, 96 GB Unified RAM)

### 16-Frame Window Motion Diffusion (15 Rectified-Flow Steps, CFG batch=2, 5 alternating trials)

| Configuration | Median s/window | Min-Max Range | ms / step | Window FPS | Peak Metal RAM | Load Time | Speedup vs PT MPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream PyTorch MPS FP32 (1 run) | 22.20 s | - | 1,480.1 | 0.72 | - | - | 1.00x |
| MLX FP32 baseline (unfused, uncached, 3 trials) | 18.83 s | 18.82-19.17 s | 1,255.4 | 0.85 | 7.95 GB | - | 1.18x |
| **MLX FP32 optimized (Metal 3 + KV-Cache + Dedup0)** | **15.12 s** | **15.11-15.13 s** | **1,008.2** | **1.06** | **12.92 GB** | **0.21 s** | **1.47x** |
| **MLX FP16 optimized (Metal 3 + KV-Cache + Dedup0, no quant)** | **13.29 s** | **13.29-13.30 s** | **886.3** | **1.20** | **5.23 GB** | **0.17 s** | **1.67x** |

### End-to-End 4D Mesh Animation (Full 4-Model Pipeline, Real Assets)

| Run | Total 4D Time | Load | Peak Metal RAM | Factorize (12 copies) | DINOv2-Large | Motion DiT | Sparse ARAP + Metal 3 LBS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kangaroo 46f (MLX FP16, no quant)** | **44.61 s** | **0.77 s** | **6.86 GB** | 1.91 s | 0.96 s | **39.85 s (13.28 s/w)** | 1.88 s |
| **Kangaroo 46f (MLX FP32, pure FP32)** | **50.29 s** | **0.42 s** | **12.95 GB** | 2.13 s | 1.00 s | **45.25 s (15.08 s/w)** | 1.91 s |
| **Singapore Goose 48f (MLX FP16, no quant)** | **58.51 s** | **0.77 s** | **6.86 GB** | 1.94 s | 1.29 s | **53.23 s (13.31 s/w)** | 2.04 s |

## Quick Start

Convert raw `facebook/ActionMeshV2` weights to native MLX FP16 safetensors (no quantization):

```bash
python -m actionmeshv2_mlx.convert \
  --raw_dir /path/to/ActionMeshV2 \
  --out_dir /path/to/actionmeshv2_mlx_fp16 \
  --dtype float16 \
  --representations mesh
```

Animate a 3D mesh from a video in lossless FP16 (or `--dtype float32` for pure FP32) and render a 3-panel Metal 3 showcase MP4:

```bash
python -m actionmeshv2_mlx.cli \
  --input frames_or_video.mp4 \
  --asset mesh.glb \
  --output output/ \
  --weights_dir /path/to/actionmeshv2_mlx_fp16 \
  --dinov2_dir /path/to/dinov2-large \
  --triposg_vae_dir /path/to/TripoSG/vae \
  --dtype float16 \
  --render_mp4 output/showcase.mp4
```

## License and Attribution

The code in `actionmeshv2_mlx/` is an independent Apple Silicon MLX/Metal 3 implementation. Pretrained weights are derived from [facebook/ActionMeshV2](https://huggingface.co/facebook/ActionMeshV2) (Remy Sabathier, David Novotny, Niloy J. Mitra, Tom Monnier, Meta Reality Labs, 2026) and remain subject to Meta's **FAIR Noncommercial Research License** (`LICENSE.txt`).

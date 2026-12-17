# Wan 2.2 Animate-2 Native Apple Silicon Port (MLX + Metal 3)

Native Apple Silicon port and Metal 3 kernel optimization suite for **Wan 2.2 Animate-2** (40-layer, 5120-dim, 40-head DiT + WanVAE) built on MLX and bare-metal Metal 3 compute kernels under `mlx-asm`.

## Components

| File | Purpose |
|---|---|
| `wan_metal_kernels.py` | Fused Metal 3 compute kernels: AdaLN, RMSNorm + 3D RoPE + transpose, Dual-KV FlashAttention-2 (`BQ=64, BK=16`, zero-SMEM softmax), Block-Sparse Dual-KV FA2 (`pool_q64`, `pool_k64`, `block_topk64`, sparse FA2), per-row INT8 + FP16-scale KV cache quantization with on-the-fly dequant, fused Dual Cross-Attention, vectorized `uint4` gated residual add and GELU. |
| `wan_animate2_mlx.py` | 40-layer Q8-quantized DiT (`WanAnimate2DiT`) with reference-image KV caching, block-sparse dual-KV self-attention, INT8 KV cache, and streaming per-layer eval guard. |
| `wan_vae_mlx.py` | Native MLX FP16 `WanVAE` encoder/decoder (24x faster than CPU/MPS fallback). |
| `convert_transformer_q8.py` | Converts the Hugging Face Wan 2.2 Animate-2 transformer checkpoint into MLX 8-bit (`group_size=64`) safetensors. |
| `precompute_text_embeds.py` | Precomputes T5 text prompt embeddings (`prompt_embeds.npz`) so inference needs no text encoder at runtime. |
| `run_wan_animate2_fast.py` | Multi-segment production CLI runner with per-segment checkpointing, native MLX FP16 VAE, and ffmpeg audio/video stitching. |
| `run_wan_animate2.py` | Single-segment reference CLI runner. |
| `bench_harness.py` | Frozen 2-layer DiT benchmark harness (`cached_per_layer_ms`, `extract_per_layer_ms`, peak Metal RAM, cosine similarity against `baseline_ref.npz`). |
| `decision.tsv` | Full hillclimb experiment log from baseline (`3,284.19 ms/layer`) to `1,610.82 ms/layer`. |

## Verified Benchmarks (Apple Mac Studio M3 Ultra, 60-Core GPU, 96 GB Unified RAM)

Measured at `832x480` @ 16 fps (81 frames / 34,320 tokens) via `bench_harness.py` (2-layer DiT harness):

| Step | Change | Cached ms/layer | Delta vs Prev | Peak RAM (2L) | Cosine Sim | Verdict |
|---|---|---:|---:|---:|---:|---|
| 0 | Initial MLX Q8 port (baseline) | 3,284.19 ms | 0.0% | 18.62 GB | 1.000000 | kept |
| 2 | Custom Metal fused AdaLN, RMSNorm+3D RoPE, Res+LN3, GELU | 2,987.12 ms | -7.2% | 18.36 GB | 0.999989 | kept |
| 3 | Fused 15360 QKV QMM (blew SLC cache) | 3,112.34 ms | +4.2% | 18.36 GB | 0.999989 | reverted |
| 4 | Exact dense Metal 3 Dual-KV FA2 (`BQ=64, BK=16`, zero-SMEM softmax) | 2,831.73 ms | -5.2% | 8.20 GB | 0.999989 | kept |
| 5 | Metal 3 Block-Sparse Dual-KV FA2 (`density=0.20`, frame0 + same + ref + TopK) | 1,613.07 ms | -43.0% | 8.20 GB | 0.999410 | kept |
| 6a | Metal per-row INT8 KV cache + on-the-fly FA2 dequant | 1,615.15 ms | +0.1% | 7.54 GB | 0.999410 | kept |
| **6b** | **Fused Metal Dual Cross-Attn + `uint4` ResAdd/GELU + 40L stream eval** | **1,610.82 ms** | **-0.3%** | **7.54 GB** | **0.999409** | **kept** |

Summary vs baseline:
- **DiT per-layer speed:** `3,284.19 ms` -> **`1,610.82 ms/layer`** (**2.04x faster / -51.0%**, `cos_sim = 0.999409`).
- **Peak Metal RAM (2L harness):** `18.62 GB` -> **`7.54 GB`** (**-59.5%**; saves ~13.2 GB of KV cache across 40 layers).
- **End-to-end 832x480 segment (81 frames / 5.06s video, 4 DiT steps + native MLX FP16 VAE):** ~`430.1s` (~7.2 min) per 5s segment.

## Quick Start

1. Convert the transformer checkpoint to MLX Q8:

```bash
python convert_transformer_q8.py
```

2. Precompute text prompt embeddings:

```bash
python precompute_text_embeds.py
```

3. Run multi-segment video generation:

```bash
python run_wan_animate2_fast.py \
  --video input.mp4 \
  --ref ref.png \
  --out output.mp4
```

## Hillclimbing Further

Run the frozen 2-layer benchmark harness to measure any new kernel or graph optimization against the current `1,610.82 ms/layer` mark:

```bash
python bench_harness.py
```

High-leverage next targets:
- Fused Q8 GEMM + Metal epilogue (AdaLN / bias / SiLU) to cut memory traffic on the 5120-dim MLP and attention projections.
- Lower-bit (Q4/Q6) selective quantization on MLP weights with parity gating.
- Lowering block-sparse density or adaptive per-head sparsity schedules.

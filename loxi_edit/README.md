# Loxi-Edit Native Apple Silicon Port (MLX + Metal 3)

Native Apple Silicon port of [Soul-AILab/Loxi-Edit](https://github.com/Soul-AILab/Loxi-Edit) (`arXiv:2612.12697`, 1.3B 4-step autoregressive character replacement diffusion) built on MLX and bare-metal Metal 3 compute kernels under `mlx-asm`.

## Architecture and Dependency Mapping

| Upstream NVIDIA / CUDA Component | Apple Silicon Port (`loxi_edit/`) |
|---|---|
| PyTorch CUDA + `torch.compile(inductor)` | Native MLX GPU graph + unified memory |
| Triton `_rope_apply_opt_kernel` (`wan::rope_apply`) | Fused Metal 3 `loxi_rope_bshd_to_bhsd` + `loxi_rope_bhsd` (`metal_kernels.py`) |
| SageAttention v2.2.0 / FlashAttention-2 (`NHD`) | Head-first KV cache + MLX Steel FlashAttention |
| Triton SLA sparse attention (`sla_kernel_ar.py`) | Bare-metal Metal 3 `simdgroup_matrix` 8-simdgroup split-D block-sparse FlashAttention (`loxi_sla_flash_attn_32x32`) |
| CUTLASS MXFP8 / vLLM FP8 GEMM (`blocks.*`) | Native BF16 / FP16 Metal 3 GEMM + optional MLX `nn.quantize` (4-bit / 8-bit) |
| PyTorch `WanLayerNorm` + AdaLN modulation + residual | Fused Metal 3 `loxi_adaln_modulate` + `loxi_gated_residual` |
| PyTorch `WanVAE` `RMS_norm` + `SiLU` (NCDHW) | Channels-last NDHWC `WanVAE` + fused SIMD-group Metal 3 `loxi_vae_rmsnorm_silu` |
| Constant `replace.npz` T5 context + fixed 4 timesteps | Precomputed cross-attention `(K, V)` across all 30 blocks and cached timestep embeddings |
| `cv2` + `diffusers` export (`-an`, strips audio) | Streaming `ffmpeg` rawvideo pipes + `StreamingSession` frame API with AAC audio pass-through and A/V sync |

## Numerical Parity (M3 Ultra vs Upstream PyTorch FP32)

Verified via `python -m loxi_edit.verify_parity --ckpt_dir <CKPT_DIR>` against untouched upstream `Soul-AILab/Loxi-Edit` code and real Hugging Face weights:

| Component | Max Abs Error | Mean Abs Error | Cosine Similarity |
|---|---:|---:|---:|
| Metal 3 RoPE vs MLX | 0.000002 | 0.000000 | 1.000000 |
| Metal 3 AdaLN Modulate vs MLX | 0.003906 | 0.000000 | 1.000000 |
| Metal 3 Gated Residual vs MLX | 0.000001 | 0.000000 | 1.000000 |
| Metal 3 VAE RMSNorm+SiLU vs MLX | 0.000000 | 0.000000 | 1.000000 |
| Metal 3 `simdgroup_matrix` SLA (dense LUT) vs MLX SDPA | 0.000490 | 0.000000 | 0.999999 |
| Streaming WanVAE Encode Chunk 0 vs PyTorch | 0.000002 | 0.000000 | 1.000000 |
| Streaming WanVAE Encode Chunk 1 (cached) vs PyTorch | 0.000004 | 0.000001 | 1.000000 |
| Streaming WanVAE Decode (cached) vs PyTorch | 0.000091 | 0.000005 | 1.000000 |
| 30-Layer DiT Step 0 (`start_idx=0`) vs PyTorch | 0.000154 | 0.000006 | 1.000000 |
| 30-Layer DiT Step 1 (`start_idx=2`, KV-cached) vs PyTorch | 0.000098 | 0.000014 | 1.000000 |

## Verified Benchmarks (Apple Mac Studio M3 Ultra, 60-Core GPU, 96 GB Unified RAM)

Measured at `832x480` over 8 chunks (33 frames; steady state over 4-frame chunks 1..7 including full 8-frame sliding window chunks 5..7, median of 3 trials for the hillclimbed native MLX builds):

| Configuration | Resolution | Steady FPS | Latency (ms/frame) | Chunk Total (ms) | Enc / DiT / Dec (ms) | Peak Metal RAM | Load Time |
|---|---|---:|---:|---:|---|---:|---:|
| Initial baseline (BF16 dense, unoptimized VAE cache) | 832x480 | 0.39 | 2,590.5 | 10,361.9 | 1,750.3 / 4,772.3 / 3,839.3 | 28.51 GB | 1.76 s |
| Pre-hillclimb BF16 dense (Metal 3 + 16 GB cache) | 832x480 | 0.70 | 1,438.8 | 5,755.3 | 686.1 / 3,986.5 / 1,082.7 | 26.34 GB | 0.80 s |
| Pre-hillclimb BF16 + Metal 3 SLA (`topk=0.15`) | 832x480 | 0.78 | 1,289.2 | 5,156.7 | 662.6 / 3,410.8 / 1,083.3 | 26.34 GB | 1.39 s |
| **Hillclimbed native MLX BF16 dense** (median of 3: 0.807-0.813) | 832x480 | **0.81** | **1,231.9** | **4,927.5** | **448.7 / 3,662.2 / 811.5** | **24.32 GB** | **0.29 s** |
| **Hillclimbed native MLX BF16 + Metal 3 SLA** (`topk=0.15`, median of 3: 0.972-0.984) | 832x480 | **0.98** | **1,019.1** | **4,076.5** | **446.4 / 2,792.4 / 827.8** | **24.32 GB** | **0.29 s** |
| Pre-hillclimb BF16 + Metal 3 SLA (`topk=0.15`) | 640x368 | 1.41 | 707.8 | 2,831.2 | 300.0 / 1,809.3 / 721.8 | 19.51 GB | 0.81 s |
| Pre-hillclimb BF16 + Metal 3 SLA (`topk=0.15`) | 512x288 | 2.27 | 439.8 | 1,759.3 | 185.0 / 1,105.1 / 469.2 | 14.34 GB | 0.81 s |

Microbenchmark of standalone self-attention at 832x480 steady state (`Q=3120`, `K=12480`, 12 heads, `D=128`):
- MLX Steel dense SDPA: `15.34 ms`
- Pre-hillclimb Metal 3 32x32 SLA (26% blocks kept): `8.76 ms` (`1.75x` faster)
- **Hillclimbed zero-staging `BK=64` Metal 3 SLA**: **`6.64 ms` BF16 / `6.37 ms` FP16** (**`2.31x-2.41x` faster**)

## Quick Start

Convert the raw Hugging Face checkpoint once to zero-torch native MLX safetensors (pre-transposed VAE conv weights, pre-fused QKV, cached cross-attention K/V and timestep embeddings):

```bash
python -m loxi_edit.convert \
  --ckpt_dir /path/to/Soul-AILab--Loxi-Edit \
  --out_dir /path/to/loxi_mlx_bf16 \
  --dtype bfloat16
```

Run inference directly from the converted native MLX checkpoint:

```bash
python -m loxi_edit.cli \
  --ckpt_dir /path/to/loxi_mlx_bf16 \
  --video clip.mp4 \
  --image ref.png \
  --output edited.mp4 \
  --height 832 --width 480 \
  --dtype bfloat16 \
  --sla --sla-topk 0.15 \
  --no-side-by-side \
  --dura-print
```

Run numerical parity verification:

```bash
python -m loxi_edit.verify_parity --ckpt_dir /path/to/Soul-AILab--Loxi-Edit
```

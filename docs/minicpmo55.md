# MiniCPM-o 5.5 on Metal 3/4 (`mlx-asm`)

Native C11 + Objective-C Metal 3/4 inference engine for [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5), built directly inside `mlx-asm` with zero third-party runtime dependencies (only system `Metal` and `Foundation` on macOS, or portable C11 `-lm -lpthread` on Linux/POSIX).

## Architecture and Model Inspection

`openbmb/MiniCPM-o-5_5` is a 35B-total / 3B-active omni-modal Mixture-of-Experts model combining a hybrid linear/full-attention language backbone with native Vision and Audio encoders:

- **Language backbone (`qwen35moe`, 34.66B params, ~3B active)**:
  - 40 layers in a 3:1 hybrid layout: **30 GatedDeltaNet (GDN) linear-attention layers** (`full_attention_interval=4`, `HK=16`, `HV=32`, `head_dim=128`, depthwise causal `conv1d` kernel=4, L2-normalized Q/K, gated RMSNorm) and **10 Full GQA attention layers** (`n_heads=16`, `n_kv_heads=2`, `head_dim=256`, `rope_dim=64` partial rotary at `theta=1e7`, QK-RMSNorm, sigmoid output gate).
  - Sparse MoE on every layer: `hidden_size=2048`, **256 routed experts** (`top_k=8`, `n_ff=512` SwiGLU) plus **1 gated shared expert** (`n_ff=512`).
  - Vocabulary: `248,320` tokens (`gpt2`/Qwen BPE), `context_length=262,144`, chat template with `<|im_start|>`, `<|im_end|>`, `<think>`/`</think>` (default non-thinking prefix `<think>\n\n</think>\n\n`), `(<image>...</image>)`, and `<|audio_start|>...<|audio_end|>`.
  - Quantized GGUF (`MiniCPM-o-5_5-Q4_K_M.gguf`, 21.15 GB): mixed `Q4_K` (attention QKV/gate/Q/K, MoE gate/up) and `Q6_K` (attention V/O, `ssm_out`, MoE down, `lm_head`), plus `F32` norms/router/GDN parameters.
- **Vision tower (`MiniCPM-o-5_5-vision-F16.gguf`, 1.00 GB F16)**:
  - 27-layer SigLIP2-style ViT (`d=1152`, `n_heads=16`, `head_dim=72`, `n_ff=4304`, `patch=14`, 70x70 bilinearly interpolated positional embeddings, `gelu_pytorch_tanh`).
  - Inline `vit_merger` inserted after layer 6 (`insert_layer_id=6`): 2x2 local window self-attention followed by 2x2 spatial patch merge (`4x1152 -> 17216 -> 1152` with residual).
  - Final `resampler` 2x2 merge (`4608 -> 4608 -> 2048` GELU MLP), compressing a 448x448 image (32x32 patches) by 16x down to **64 LLM tokens**.
- **Audio tower (`MiniCPM-o-5_5-audio-F16.gguf`, 602 MB F16)**:
  - 24-layer Whisper-medium encoder (`n_mel=80`, two 1D convolutions with stride 1 and stride 2, `d_model=1024`, `n_heads=16`, `head_dim=64`, `n_ff=4096`, GELU, 1500 max positions).
  - 2-layer ReLU `MultiModalProjector` (`1024 -> 2048 -> 2048`) followed by `AvgPool1d(kernel=5, stride=5)`, producing 10 Hz audio tokens (60 tokens for a 6-second clip).
  - Built-in 16 kHz WAV reader and 80-mel STFT feature extractor (`mcpo_audio_wav_to_mel`, parallelized across frames via `dispatch_apply` on macOS).

## Key Engineering and Metal 3/4 Optimizations

1. **Zero-copy multi-window GGUF `mmap` + `MTLResidencySet`**: Maps 21+ GB GGUFs into page-aligned shared buffers (splitting cleanly around Metal's per-buffer size limit) pinned via `MTLResidencySet` on macOS 15+, using `[queue commandBufferWithUnretainedReferences]` to minimize per-token host overhead. Wired physical footprint is `1.41 GB` (`0.35 GB` RSS) in `NATIVE` mode.
2. **Optional planar 4-bit `Q4A` weight repacking (`--q4a`)**: Repacks `Q4_K`/`Q6_K`/`Q8_0` matrices at load time into planar group-64 affine 4-bit blocks (`uint2` nibbles + `half2` scale/min) with branchless `q4a_dot16_ns` (`1, 1/16, 1/256, 1/4096` exact FP32 prescaling) for GEMV and 0-ULP IEEE-754 `0x3C00` nibble decoding (`deq16_q4a_h`) for tensor-core GEMM.
3. **Barrier-minimized single-command-buffer decode (-110 GPU barriers/token)**:
   - Uses `MTLDispatchTypeConcurrent` with explicit `MTLBarrierScopeBuffers` barriers.
   - **Fused `attn_norm` RMS into M=1 input projections** (`mcpo_gemv_{q4a,q6_k,q4_k,q8_0}_nt1_rms`, `mcpo_gdn_ba_proj_rms`), eliminating 40 `mcpo_rmsnorm` dispatches and 40 full GPU barriers per token.
   - **Fused `post_norm` RMS into M=1 router GEMV** (`mcpo_router_gemv_f16_m1_rms`), overlapping router projection concurrently with `post_norm` and eliminating 40 more GPU barriers per token.
   - **Fused GDN gated-RMSNorm into recurrence + TG-cached `ssm_out`** (`mcpo_gdn_rec_dec128_fused`, `mcpo_ssm_out_{q4a,q6_k}_nt1`), eliminating 30 `mcpo_gdn_norm_gated` dispatches and 30 GPU barriers per token.
   - **FP16 (`half4`) GDN `ssm_state` storage** with FP32 recurrence in registers, halving 30-layer GDN state RAM and DRAM traffic (`62.9 MB -> 31.5 MB` for B=1, `503 MB -> 252 MB` for B=8).
4. **Bandwidth-tuned decode (`M=1`) and hardware RegMMA batch/verify (`M=2..8`)**:
   - Zero-spill `NT=1` specializations for `Q4A` (4 rows/sg, 64 thr/TG), `Q6_K` (4 rows/sg, 64 thr/TG with 2-block-parallel 16-thread `q6_k_lane16_dot_s` and `float4` X loads in `moe_dn` and `lm_argmax`), and `Q4_K` (2 rows/sg, 128 thr/TG).
   - **RegMMA matrix-engine `M=2..8` Q4A GEMM & LM-head argmax**: `mcpo_mm_q4a_nt8` (64 rows/TG, K=128 double-buffered `simdgroup_half8x8 -> float8x8`), `mcpo_mm_q4a_nt8_32r` (32 rows/TG in-TG split-K=2 for `N <= 2048`), and `mcpo_mm_q4a_lm_argmax_s1` (balanced 1024-part tile split with `simd_max`/`simd_min` reduction), accelerating `B=8` by `+33.3%` (`292.55 -> 389.99 agg tok/s`) and `B=4` by `+13.8%` (`235.12 -> 267.68 agg tok/s`).
   - Expert deduplication (`mcpo_moe_dedup_small` + indirect dispatch) for `B=2..8` and speculative verify.
5. **Lossless SAM suffix speculative decoding (`--sam`, `--sam-k N`)**:
   - Integrates `src/ngram_sam.c` (`min_match=6`, `K=7` draft tokens, adaptive cooldown) with zero-copy read-only GDN verify (`mcpo_gdn_conv_l2_verify`, `mcpo_gdn_rec_verify128`) and an async pipelined single-command-buffer 30-layer parallel GDN commit (`mcpo_gdn_commit_conv_one`, `mcpo_gdn_commit_ssm_one128`).
   - Preserves 100% greedy token parity (`313/313` Q4A, `315/315` NATIVE on Python code refactoring) while accelerating structured code edits by `1.64x` (`155.24 -> 254.45 tok/s` Q4A, `acc=3.43`) with zero overhead on non-matching prose.
6. **High-throughput prefill (`MCPO_PF_CHUNK=512`) and Metal 4 `matmul2d` (`src/metal/minicpmo_metal4.metal`)**:
   - Metal 3: single-chunk 512-token pass, indirect bucketed MoE (`MOE_MT=32`), swizzled 64x64x32 dense GEMMs, 8-head tensor-core FlashAttention (`mcpo_pf_gqa_8h_m3`), token-parallel `mcpo_gdn_conv_l2_pf_par`, and 16-token staged `mcpo_gdn_rec_pf128`.
   - Metal 4 (auto-gated on macOS 26+ Apple M5 via `mcpo_m4_layout_probe`, `--metal4 auto|on|off`): **`32x128` 2-fragment `D0+D1` `matmul2d(16, 32, 16)` dense GEMMs** eliminating 4x redundant weight loads across simdgroups, **cached-scale `Q4_K`/`Q6_K`/`Q8_0` decoders** (reusing 64-K `Q4_K` scale/nibble pairs and 4-quad `Q6_K` `ql`/`qh` loads), and **split-simdgroup MoE prefill** (`sg < 2` gate, `sg >= 2` up, split-K=2, 8 KB SMEM; `32x128` `D0+D1` MoE down achieving 100% simdgroup utilization).

## Build and Usage

```bash
make minicpmo
make test-minicpmo
```

CLI examples (macOS Metal 3/4 or Linux CPU via `--cpu`):

```bash
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf -p "Explain Mixture-of-Experts in two sentences." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a -p "Write a thread-safe LRU cache in Python." -n 512
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a --sam -p "Refactor this Python class..." -n 512
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --vision MiniCPM-o-5_5-vision-F16.gguf --image photo.ppm -p "Describe this image." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --audio MiniCPM-o-5_5-audio-F16.gguf --wav speech.wav -p "Transcribe the audio." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a --bench-pp 512 --bench-tg 128 --bench-batch 8 --bench-nano --repeats 5
```

## Accuracy and Parity Verification

All tests passed with 0 compiler warnings on Linux x86-64, Apple M3 Ultra (Metal 3), and Apple M5 (Metal 4):

1. **PyTorch / HuggingFace `transformers 5.3.0` (`Qwen3_5MoeForCausalLM`) parity** (`tools/verify_minicpmo_pytorch.py`, exact MiniCPM-o 5.5 head geometry `n_heads=16, n_kv_heads=2, head_dim=256, rope_dim=64, sd=128`, 4 layers: 3 GDN + 1 Full Attn, 16-token prefill + KV/GDN cached decode step):
   - **C11 CPU vs PyTorch FP32**: prefill `cos=1.000000` (`max_err=2.25e-5`), decode `cos=1.000000` (`max_err=9.42e-6`), exact argmax match (`18`, `17`).
   - **Apple M3 Ultra Metal 3 vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.79e-3`), decode `cos=1.000000` (`max_err=3.06e-3`), exact argmax match.
   - **Apple M5 Metal 4 (`m4=1`) vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.49e-3`), decode `cos=0.999999` (`max_err=3.11e-3`), exact argmax match.
2. **Synthetic quantized & omni-modal unit tests (`tests/test_minicpmo.c`)**:
   - `Q4_K/Q6_K` Metal vs CPU: prefill `cos=0.999989`, decode `cos=0.999991` (M3 Ultra) / `cos=0.999988`, `0.999990` (M5 M4).
   - `Q8_0` Metal vs CPU: prefill `cos=0.999995`, decode `cos=0.999995`.
   - `Q4A` Metal 4 vs Metal 3: prefill `cos=1.000000`, decode `cos=1.000000` (and 4L exact-width `pp512` `cos=1.000000`, `max_err=1e-5`).
   - Vision ViT + merger + resampler Metal vs CPU: `cos=1.000000` (`max_err=4.2e-4`).
   - Audio Whisper + projector + AvgPool1d(5) Metal vs CPU: `cos=1.000000` (`max_err=1.4e-4`).
   - Multi-user batch `B=4` determinism and `SAM` 64/64 exact parity: PASS on M3 Ultra and M5 Air.
3. **Real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` parity**:
   - Raw prompt `"The capital of France is"` (32 tokens): **32/32 tokens 100% identical** (`NATIVE` vs `llama.cpp`, and `FINAL` vs `BASE` on both `NATIVE` and `Q4A`).
   - Chat prompt `"Explain Mixture-of-Experts in one sentence."` (greedy to EOS): **100% character-for-character identical to EOS** (`NATIVE` vs `llama.cpp`).
   - Multi-user batch `B=4` and `B=8` vs `B=1` on real 35B `Q4A`: **32/32 exact match** across all streams (`self_diff=0`, `vs_B1=0/32`).
   - Lossless `--sam` vs AR on Python code refactoring (real 35B): **313/313 exact match** (`Q4A`) and **315/315 exact match** (`NATIVE`).
   - Real end-to-end Vision (`example1.jpg` -> 64 tokens -> 35B LLM) and Audio (`user_audio.wav` -> 60 tokens -> 35B LLM): verified accurate end-to-end multimodal responses.

## Verified Benchmarks

### Apple M3 Ultra (Mac Studio, 60-core GPU, 96 GB Unified RAM, macOS 15.6, Metal 3.2)

- **Protocol**: Alternating repeated trials (`5` to `10` runs per arm) on real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` (21.15 GB), reporting median and `[min..max]` range. Live Studio services (Qwen4 8081, nemo-speech 8096) remained untouched and healthy.
- **Limiter**: Single-stream `M=1` Q4A decode (`159.21 tok/s`, `6.28 ms/tok`, peaking at `160.68 tok/s`) is near the combined DRAM bandwidth + barrier floor (`~1.88 GB` active weight + FP16 GDN state traffic at `~500 GB/s` single-GEMV sustained bandwidth plus ~210 remaining irreducible layer barriers).

| Workload (M3 Ultra, 35B `MiniCPM-o-5_5-Q4_K_M.gguf`) | `llama-bench` (`-fa 1`) | Initial Port (`85c2237`) | Final Optimized (`6cc6cef`) | Verdict (Final vs Baseline / `llama-bench`) |
|---|---:|---:|---:|---|
| **`tg128` Q4A (pure AR, tok/s)** | `106.03` `[80.65..106.72]` | `142.71` `[142.22..144.38]` | **`159.21`** `[158.39..160.68]` | **+11.6% vs base, +50.2% vs `llama-bench`** |
| **`tg128` NATIVE (0-copy, tok/s)** | `106.03` `[80.65..106.72]` | `105.09` `[104.90..105.39]` | **`113.61`** `[113.15..114.88]` | **+8.1% vs base, +7.2% vs `llama-bench`** |
| **`pp512` NATIVE (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2055.4` `[2054.2..2056.5]` | **`2049.1`** `[2047.8..2049.4]` | **+4.8% vs `llama-bench`** (`TTFT 249.9 ms`) |
| **`pp512` Q4A (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2177.8` `[2174.7..2178.4]` | **`2167.5`** `[2163.7..2177.8]` | **+10.9% vs `llama-bench`** (`TTFT 236.2 ms`) |
| **`pp2048` Q4A (tok/s)** | `1922.2` `[1842.0..1922.9]` | `2055.0` `[2053.3..2058.3]` | **`2048.5`** `[2046.4..2051.0]` | **+6.6% vs `llama-bench`** (`TTFT 999.7 ms`) |
| **Batch `B=4` Q4A (`n=128`, agg tok/s)** | n/a | `235.12` `[234.83..235.53]` | **`267.68`** `[266.94..268.24]` | **+13.8% vs base** (`66.92 tok/s/user`) |
| **Batch `B=8` Q4A (`n=128`, agg tok/s)** | n/a | `292.55` `[292.13..293.15]` | **`389.99`** `[389.26..390.11]` | **+33.3% vs base** (`48.75 tok/s/user`) |
| **Code-edit `--sam` Q4A (`313/313` exact)** | n/a | `155.24` (AR) | **`254.45`** `[254.26..255.54]` | **+63.9% (1.64x AR, `acc=3.43`)** |
| **Code-edit `--sam` NATIVE (`315/315` exact)** | n/a | `112.23` (AR) | **`135.38`** `[135.23..135.73]` | **+20.6% (1.21x AR, `acc=3.38`)** |
| **Vision `448x448 -> 64 tok` (1.0 GB F16)** | n/a | `55.83 ms` `[55.78..55.97]` | **`55.91 ms`** `[55.81..55.94]` | steady |
| **Audio `5s mel -> 50 tok` (602 MB F16)** | n/a | `25.95 ms` (6s wav) | **`22.35 ms`** `[22.31..22.43]` | steady |
| **Load time / Peak phys (RSS)** | n/a | `2.73 s` / `1.34 GB` (NAT) | **`2.24 s` / `1.41 GB` (NAT)** | **`6.00 s` / `19.31 GB` (Q4A)** |

#### `nanoattention` 4-Prompt Coding Suite (`lru_cache`, `json_parser`, `sql_engine`, `diff_patch`, `max_tokens=512`, greedy, M3 Ultra)

Reference rows for `mlx_lm` and `nanoattention` (`nano_raw_m1`, non-speculative base AR) come from `nanoattention-bench/decode_bench_results.json` on the identical 40-layer 35B-A3B 4-bit backbone on the same M3 Ultra GPU and 4 prompts (`ctx=4096`, `max_tokens=512`).

| Engine (M3 Ultra, 4 coding prompts, `max_tokens=512`) | Decode median (tok/s) | Prefill / TTFT | Load time | Peak phys / RSS |
|---|---:|---:|---:|---:|
| `mlx_lm` 4-bit (`decode_bench_results.json`, 35B-A3B) | `63.62` `[63.45..63.79]` | `463.0 tok/s` (`116.6 ms`) | `5.35 s` | `31.0 GB` / `28.05 GB` |
| `nanoattention` `nano_raw_m1` 4-bit (base AR, 35B-A3B) | `107.74` `[107.02..108.68]` | `890.9 tok/s` (`59.5 ms`) | `15.04 s` | `20.0 GB` / `0.19 GB` |
| `mlx-asm` MiniCPM-o 5.5 **NATIVE** (0-copy, 12 runs) | **`113.57`** `[113.34..113.91]` | `500.2 tok/s` (`87.4 ms`) | `2.24 s` | `1.41 GB` / `0.35 GB` |
| `mlx-asm` MiniCPM-o 5.5 **Q4A** (pure AR, 12 runs) | **`158.08`** `[157.79..158.32]` | `534.9 tok/s` (`81.2 ms`) | `6.00 s` | `19.31 GB` / `18.23 GB` |

On the 4-prompt coding suite (`max_tokens=512`), `mlx-asm --q4a` pure AR reaches **`158.08 tok/s`** (**2.48x faster** than `mlx_lm` `63.62 tok/s` and **+46.7% faster** than `nanoattention` `nano_raw_m1` `107.74 tok/s`, `0.3%` min-max spread across all 12 runs), and zero-copy `NATIVE` reaches **`113.57 tok/s`** (**+5.4% faster** than `nano_raw_m1` with `1.41 GB` physical RAM).

### Apple M5 MacBook Air (10-core GPU, 32 GB Unified RAM, macOS 26.6.2, Metal 4 SDK 27.3, AC Power 100%)

- **Memory protocol**: To avoid SSD swap on the 32 GB laptop (~17 GB OS/active), benchmarks ran strictly in-RAM on (a) real 1.00 GB Vision F16 and 602 MB Audio F16 towers and (b) an exact-width 4-layer (1/10th depth, 2.19 GB) MiniCPM-o 5.5 `Q4_K`/`Q6_K` GGUF (`D=2048, HK=16, HV=32, SD=128, n_heads=16, n_kv=2, hd=256, E=256 top8, n_ff=512`), measured in 2x5 alternating A/B trials on idle M5 GPU (`0%` utilization before run).

| Workload (M5 Air, 4L exact-width / real towers, idle GPU) | Initial M4 (`85c2237`) | Optimized M3 (`--metal4 off`) | Optimized M4 (`--metal4 on`) | Verdict |
|---|---:|---:|---:|---|
| **4L `pp512` NATIVE (`Q4_K`/`Q6_K`)** | `5776.3` `[5743.1..5799.9]` | `5833.4` `[5816.8..5840.7]` | **`8181.1`** `[8133.2..8259.0]` | **+41.6% vs base M4, +40.2% vs M3** |
| **4L `pp512` Q4A (`--q4a`)** | `8436.3` `[8322.2..8526.7]` | `6045.5` `[6006.6..6053.4]` | **`8685.8`** `[8611.8..8751.7]` | **+3.0% vs base M4, +43.7% vs M3** |
| **4L `tg128` NATIVE (`Q4_K`/`Q6_K`)** | `509.9` `[499.2..520.0]` | n/a | **`525.1`** `[514.4..528.8]` | **+3.0% vs base (+11.4% vs `llama-bench` `471.4`)** |
| **4L `tg128` Q4A (`--q4a`)** | `594.8` `[584.7..597.8]` | n/a | **`609.3`** `[600.1..615.9]` | **+2.4% vs base (+29.3% vs `llama-bench` `471.4`)** |
| **4L Batch `B=4` Q4A (`n=128`, agg)** | `1136.3` `[1133.4..1138.2]` | n/a | **`1299.9`** `[1289.3..1304.2]` | **+14.4% vs base** (`325 tok/s/user`) |
| **4L Batch `B=8` Q4A (`n=128`, agg)** | `1274.3` `[1264.0..1285.0]` | n/a | **`1652.7`** `[1645.2..1668.7]` | **+29.7% vs base** (`207 tok/s/user`) |
| **Kernel NATIVE `M=256` (`8192x2048`)** | `2.364 ms` (`3.63 TFLOP/s`) | n/a | **`1.446 ms`** (**`5.94 TFLOP/s`**) | **+63.6% vs base M4** |
| **Kernel Q4A `M=256` (`8192x2048`)** | `1.452 ms` (`5.92 TFLOP/s`) | `2.465 ms` (`3.48 TFLOP/s`) | **`1.330 ms`** (**`6.46 TFLOP/s`**) | **+9.1% vs base M4, +85.3% vs M3** |
| **Kernel Q4A `M=4` (`8192x2048`)** | `0.125 ms` (`75.6 GB/s`) | n/a | **`0.078 ms`** (**`120.4 GB/s`**) | **+60.3% vs base (RegMMA)** |
| **Real Vision `448x448 -> 64 tok` (1.0 GB F16)** | `222.51 ms` `[219.24..225.33]` | `235.52 ms` | **`222.51 ms`** (baseline M4) | **+5.8% M4 vs M3** |
| **Real Audio `user_audio.wav -> 60 tok` (602 MB F16)** | `79.79 ms` `[78.53..80.89]` | `87.89 ms` | **`79.79 ms`** (baseline M4) | **+10.2% M4 vs M3** |

## License and Attribution Notes

- Upstream [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) model weights and reference modeling code are released under the **Apache License 2.0 (`Apache-2.0`)**.
- The GGUF container format (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) follows GGML specifications (`MIT`).

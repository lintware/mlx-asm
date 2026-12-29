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
  - 2-layer ReLU `MultiModalProjector` (`1024 -> 2048 -> 2048`) followed by `AvgPool1d(kernel=5, stride=5)`, producing 10 Hz audio tokens (50 tokens for 5s mel / 60 tokens for a 6-second clip).
  - Built-in 16 kHz WAV reader and 80-mel STFT feature extractor (`mcpo_audio_wav_to_mel`, parallelized across frames via `dispatch_apply` on macOS).

## Key Engineering and Metal 3/4 Optimizations

1. **Zero-copy multi-window GGUF `mmap` + immutable `MTLResidencySet`**:
   - Maps 21+ GB GGUFs into page-aligned shared buffers pinned via a deduplicated, once-committed `MTLResidencySet` on macOS 15+ (`commit` before `requestResidency` and `addResidencySet`), with deterministic buffer release before `munmap` in `mcpo_metal_destroy`.
   - Wired physical footprint is `1.41 GB` (`0.35 GB` RSS) in `NATIVE` mode.
   - In `Q4A` mode, all non-Q4A LLM slices (`tok_embd` plus ~4.5 MB of layer norm/SSM parameters) are copied into owned shared buffers so zero unused 21 GB `NoCopy` `mmap` windows exist, cutting cold TTFT by `13.7x` (`3042.9 ms -> 222.6 ms`) while keeping peak physical memory at `19.58 GB`.
2. **Strip-32 planar 4-bit `Q4A` weight layout (`--q4a`)**:
   - Repacks `Q4_K`/`Q6_K`/`Q8_0` matrices at load time into `[N_pad/32, ng, 32, 32B]` nibble strips plus `[N_pad/32, ng, 32]` `half2` scale/min headers (1 contiguous cache line for `dm`, 8 contiguous lines for `q`), enabling `half4` vectorized `dm` loads and branch-free K-loops across all 19 Metal 3 and 14 Metal 4 Q4A kernels.
   - Uses exact FP32 prescaled `q4a_dot16_ns` (`1, 1/16, 1/256, 1/4096`) for GEMV and 0-ULP IEEE-754 `0x3C00` nibble decoding (`deq16_q4a_h`) for tensor-core GEMM, yielding `+5.34%` on M3 Ultra 35B `tg128` (`162.68 -> 171.36 tok/s`) and `+11.8%` to `+13.7%` across Apple M5 `pp512`/`pp2048`/`B=4`/`B=8`.
3. **Barrier-minimized single-command-buffer decode (-121 GPU barriers/token)**:
   - Uses `MTLDispatchTypeConcurrent` with explicit `MTLBarrierScopeBuffers` barriers and `[queue commandBufferWithUnretainedReferences]`.
   - **Fused `attn_norm` RMS into M=1 input projections** (`mcpo_gemv_{q4a,q6_k,q4_k,q8_0}_nt1_rms`, `mcpo_gdn_ba_proj_rms`), eliminating 40 `mcpo_rmsnorm` dispatches and 40 barriers/token.
   - **Fused `post_norm` RMS into M=1 router GEMV** (`mcpo_router_gemv_f16_m1_rms`), overlapping router projection concurrently with `post_norm` (-40 barriers/token).
   - **Fused GDN gated-RMSNorm into recurrence + TG-cached `ssm_out`** (`mcpo_gdn_rec_dec128_fused`, `mcpo_ssm_out_{q4a,q6_k}_nt1`), eliminating 30 dispatches and 30 barriers/token.
   - **Fused 1-split GQA decode+gate** (`mcpo_gqa_decode_1split_gate`, -10 barriers/token), **fused `output_norm` + LM-head argmax with TG X-cache** (`mcpo_lm_argmax_*_nt1_rms`, -1 barrier/token), and **2-head-per-TG GDN conv step**.
   - **FP16 (`half4`) GDN `ssm_state` storage** with FP32 recurrence in registers, halving 30-layer GDN state RAM and DRAM traffic (`62.9 MB -> 31.5 MB` for B=1, `503 MB -> 252 MB` for B=8).
4. **Hardware RegMMA batch/verify (`M=2..8`) and deduplicated MoE**:
   - Zero-spill `NT=1` specializations for `Q4A` (4 rows/sg, 64 thr/TG), `Q6_K` (4 rows/sg, 64 thr/TG with 2-block-parallel 16-thread `q6_k_lane16_dot_s` and `float4` X loads in `moe_dn` and `lm_argmax`), and `Q4_K` (2 rows/sg, 128 thr/TG).
   - **RegMMA `simdgroup_half8x8 -> float8x8` `M=2..8` Q4A dense GEMM, deduplicated MoE, and LM-head argmax**: `mcpo_mm_q4a_nt8` / `mcpo_mm_q4a_nt8_32r`, `mcpo_mm_moe_{gu,dn}_dedup_q4a` (32r gate/up + 64r down + `cnt==1` `q4a_dot16_ns` fast path + tile-aware `mcpo_moe_dedup_small`), and `mcpo_mm_q4a_lm_argmax_s1` (`MCPO_ARGMAX_PARTS=1024`), lifting 35B `B=8` from `292.55` to `529.3-544.9 agg tok/s` (`+81%` to `+86%`) and `B=4` from `235.12` to `315.0-320.2 agg tok/s` (`+34%` to `+36%`).
5. **Lossless SAM suffix speculative decoding (`--sam`, `--sam-k N`)**:
   - Integrates `src/ngram_sam.c` (`min_match=6`, `K=7` draft tokens, adaptive cooldown) with zero-copy read-only GDN verify (`mcpo_gdn_conv_l2_verify`, `mcpo_gdn_rec_verify128`) and an async pipelined single-command-buffer 30-layer parallel GDN commit (`mcpo_gdn_commit_conv_one`, `mcpo_gdn_commit_ssm_one128`).
   - Preserves 100% greedy token parity (`313/313` Q4A and `315/315` NATIVE on heavy-overlap refactor; `384/384` Q4A on TTLCache refactor) while delivering up to `254.45 tok/s` (`1.64x` AR, `acc=3.43`) on repetitive code edits with zero overhead on non-matching prose.
6. **Architecture-tuned GDN prefill and full Metal 4 (`src/metal/minicpmo_metal4.metal`)**:
   - **GDN prefill recurrence**: high-occupancy `4r_4sg_ch16` (`256` TGs, `9.1 KB` TG mem, `half4` staged `q/k`, `float4` stores) for 60-core Metal 3 GPUs (M3 Ultra) and `8r_4sg_ch32` (`128` TGs, `20.25 KB` TG mem, 4x fewer `conv_out` DRAM reads) for 10-core Apple M5 Metal 4 (`+12.8%` `pp512`, `+9.7%` `pp2048`), paired with **16-token sliding-window `float4`-coalesced GDN conv1d+SiLU+L2** (`mcpo_gdn_conv_l2_pf128`, 4x fewer `qkv_in` reads and 16x fewer `w_conv` reads/TGs).
   - **Full Metal 4 suite on macOS 26+ Apple M5** (runtime-gated via `mcpo_m4_layout_probe` and `mcpo_m4_layout_probe_i8`, `--metal4 auto|on|off`):
     - **INT8 `matmul2d<int8_t, int8_t, int32_t>` Q4A prefill (`M >= 32`)**: `mcpo_m4_i8_quantize64`, `mcpo_m4_i8_gemm_q4a`, and fused `mcpo_m4_i8_pf_{shexp,moe}_{gu,dn}_q4a` reaching `0.994 ms` (`8.64 TFLOP/s`, `3.39x` Metal 3) on `M=256 8192x2048`.
     - **FP16 `32x128` 2-fragment `D0+D1` `matmul2d(16, 32, 16)` dense GEMMs & cached-scale `Q4_K`/`Q6_K`/`Q8_0`** + split-simdgroup MoE prefill + fused shared-expert prefill epilogues + **`M=2..8` Metal 4 dense (`mcpo_m4_gemm_q4a_sk`, `151.4 GB/s` at `M=4`), dedup-MoE, and LM-head argmax**.
     - **Metal 4 `matmul2d(16, 32, 16)` FlashAttention** for causal GQA prefill (`mcpo_m4_pf_gqa_8h`, `hd=256`) and bidirectional Vision (`mcpo_m4_sdpa_bidir_3`, `hd=72`, `1.88x` faster than M3) and Audio (`mcpo_m4_sdpa_bidir_2`, `hd=64`, `1.66x` faster than M3).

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

All tests passed with 0 compiler warnings in MiniCPM-o files on Linux x86-64, Apple M3 Ultra (Metal 3), and Apple M5 (Metal 4):

1. **PyTorch / HuggingFace `transformers 5.3.0` (`Qwen3_5MoeForCausalLM`) parity** (`tools/verify_minicpmo_pytorch.py`, exact MiniCPM-o 5.5 head geometry `n_heads=16, n_kv_heads=2, head_dim=256, rope_dim=64, sd=128`, 4 layers: 3 GDN + 1 Full Attn, 16-token prefill + KV/GDN cached decode step):
   - **C11 CPU vs PyTorch FP32**: prefill `cos=1.000000` (`max_err=2.25e-5`), decode `cos=1.000000` (`max_err=9.42e-6`), exact argmax match (`18`, `17`).
   - **Apple M3 Ultra Metal 3 vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.79e-3`), decode `cos=1.000000` (`max_err=3.06e-3`), exact argmax match.
   - **Apple M5 Metal 4 (`m4=1`) vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.49e-3`), decode `cos=0.999999` (`max_err=3.11e-3`), exact argmax match.
2. **Synthetic quantized & omni-modal unit tests (`tests/test_minicpmo.c`)**:
   - `Q4_K/Q6_K` Metal vs CPU: prefill `cos=0.999989`, decode `cos=0.999991` (M3 Ultra) / `cos=0.999988`, `0.999990` (M5 M4).
   - `Q8_0` Metal vs CPU: prefill `cos=0.999995`, decode `cos=0.999995`.
   - `Q4A` Metal 4 FP16 vs Metal 3: prefill `cos=1.000000`, decode `cos=1.000000`; `M=32` INT8 `matmul2d` vs Metal 3: prefill `cos=0.998220` (`argmax=(37,37)`), decode `cos=0.998167` (`argmax=(29,29)`).
   - Multi-chunk GDN prefill parity (`69` tokens single-shot vs `23+46` split vs `69x` decode): `cos=1.000000` (`max_err=2.43e-4` split, `argmax=(877,877)` and post-prefill decode `(689,689)`).
   - Vision ViT + merger + resampler Metal vs CPU: `cos=1.000000` (`max_err=4.2e-4` M3U, `5.2e-4` M5 M4; real 448x448 M4 vs M3 `cos=1.000000`, `max_err=4.8e-4`).
   - Audio Whisper + projector + AvgPool1d(5) Metal vs CPU: `cos=1.000000` (`max_err=1.4e-4` M3U, `1.5e-4` M5 M4; real 500-frame M4 vs M3 `cos=1.000000`, `max_err=6.2e-4`).
   - Multi-user batch `B=4` determinism and `SAM` 64/64 exact parity: PASS on M3 Ultra and M5 Air.
3. **Real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` parity**:
   - Raw prompt `"The capital of France is"` (32 tokens): **32/32 tokens 100% identical** (`NATIVE` vs `llama.cpp`, and final optimized vs initial port on both `NATIVE` and `Q4A`).
   - Multi-chunk technical prompt (32 tokens + 248,168-vocab logits across Strip-32 Q4A, `4r_4sg_ch16` GDN prefill, and `conv1d_pf128`): **32/32 tokens 100% identical**, `cos=0.999996`.
   - Chat prompt `"Explain Mixture-of-Experts in one sentence."` (greedy to EOS): **100% character-for-character identical to EOS** (`NATIVE` vs `llama.cpp`).
   - Multi-user batch `B=4` and `B=8` vs `B=1` on real 35B `Q4A`: **32/32 exact match** across all streams (`self_diff=0`, `vs_B1=0/32`).
   - Lossless `--sam` vs AR on Python code refactoring (real 35B): **313/313 exact match** (`Q4A`), **315/315 exact match** (`NATIVE`), and **384/384 exact match** (`Q4A` TTLCache edit).
   - Real end-to-end Vision (`example1.jpg` -> 64 tokens -> 35B LLM) and Audio (`user_audio.wav` -> 60 tokens -> 35B LLM): verified accurate end-to-end multimodal responses.

## Verified Benchmarks

### Apple M3 Ultra (Mac Studio, 60-core GPU, 96 GB Unified RAM, macOS 15.6, Metal 3.2)

- **Protocol**: Repeated trials (`5` to `12` runs per arm) on real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` (21.15 GB), reporting median and `[min..max]` range. Live Studio services (Qwen4 8081, nemo-speech 8096, EmbeddingGemma-2) remained untouched and healthy.
- **Limiter**: Single-stream `M=1` Q4A decode (`171.36 tok/s` cold idle / `166.10 tok/s` sustained, `5.84-6.02 ms/tok`) is bound by combined DRAM bandwidth across ~1.88 GB active weights + FP16 GDN state plus ~199 remaining irreducible layer barriers.

| Workload (M3 Ultra, 35B `MiniCPM-o-5_5-Q4_K_M.gguf`) | `llama-bench` (`-fa 1`) | Initial Port (`85c2237`) | Final Optimized (`95c4d43`) | Verdict (Final vs Baseline / `llama-bench`) |
|---|---:|---:|---:|---|
| **`tg128` Q4A (pure AR, tok/s)** | `106.03` `[80.65..106.72]` | `142.71` `[142.22..144.38]` | **`171.36`** `[167.72..173.41]` (warm `166.10`, peak `177.28`) | **+20.1% vs base, +61.6% vs `llama-bench`** |
| **`tg128` NATIVE (0-copy, tok/s)** | `106.03` `[80.65..106.72]` | `105.09` `[104.90..105.39]` | **`114.51`** `[114.46..115.87]` | **+9.0% vs base, +8.0% vs `llama-bench`** |
| **`pp512` Q4A (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2177.8` `[2174.7..2178.4]` | **`2206.8`** `[2205.2..2208.7]` | **+1.3% vs base, +12.9% vs `llama-bench`** (`TTFT 232.0 ms`) |
| **`pp512` NATIVE (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2055.4` `[2054.2..2056.5]` | **`2091.1`** `[2088.2..2091.6]` | **+1.7% vs base, +7.0% vs `llama-bench`** (`TTFT 244.9 ms`) |
| **`pp2048` Q4A (tok/s)** | `1922.2` `[1842.0..1922.9]` | `2055.0` `[2053.3..2058.3]` | **`2074.4`** `[2072.6..2075.4]` | **+0.9% vs base, +7.9% vs `llama-bench`** (`TTFT 987.3 ms`) |
| **`pp2048` NATIVE (tok/s)** | `1922.2` `[1842.0..1922.9]` | n/a | **`1984.5`** `[1982.0..1985.8]` | **+3.2% vs `llama-bench`** (`TTFT 1032.0 ms`) |
| **Batch `B=4` Q4A (`n=128`, agg tok/s)** | n/a | `235.12` `[234.83..235.53]` | **`315.02`** `[314.93..316.69]` (idle `320.23`) | **+34.0% to +36.2% vs base** (`78.8-80.1 tok/s/user`) |
| **Batch `B=8` Q4A (`n=128`, agg tok/s)** | n/a | `292.55` `[292.13..293.15]` | **`529.26`** `[528.27..533.39]` (idle `544.94`) | **+80.9% to +86.3% vs base** (`66.2-68.1 tok/s/user`) |
| **Code-edit `--sam` Q4A (`313/313` / `384/384` exact)** | n/a | `155.24` (AR) | **`254.45`** (heavy overlap, `acc=3.43`) / **`192.86`** (`acc=1.63`) | **1.20x to 1.64x AR (100% lossless)** |
| **Vision `448x448 -> 64 tok` (1.0 GB F16)** | n/a | `55.83 ms` `[55.78..55.97]` | **`55.98 ms`** `[55.89..56.11]` | steady |
| **Audio `5s mel -> 50 tok` (602 MB F16)** | n/a | `25.95 ms` (6s wav) | **`22.44 ms`** `[22.43..22.46]` | steady |
| **Load time / Peak phys (RSS)** | n/a | `2.73 s` / `1.34 GB` (NAT) | **`2.39-3.83 s` / `1.41 GB` (NAT)** | **`4.60-8.31 s` / `19.58 GB` (Q4A)** |

#### `nanoattention` 4-Prompt Coding Suite (`lru_cache`, `json_parser`, `sql_engine`, `diff_patch`, `max_tokens=512`, greedy, M3 Ultra)

Reference rows for `mlx_lm` and `nanoattention` (`nano_raw_m1`, non-speculative base AR) come from `nanoattention-bench/decode_bench_results.json` on the identical 40-layer 35B-A3B 4-bit backbone on the same M3 Ultra GPU and 4 prompts (`ctx=4096`, `max_tokens=512`).

| Engine (M3 Ultra, 4 coding prompts, `max_tokens=512`) | Decode median (tok/s) | Prefill / TTFT | Load time | Peak phys / RSS |
|---|---:|---:|---:|---:|
| `mlx_lm` 4-bit (`decode_bench_results.json`, 35B-A3B) | `63.62` `[63.45..63.79]` | `463.0 tok/s` (`116.6 ms`) | `5.35 s` | `31.0 GB` / `28.05 GB` |
| `nanoattention` `nano_raw_m1` 4-bit (base AR, 35B-A3B) | `107.74` `[107.02..108.68]` | `890.9 tok/s` (`59.5 ms`) | `15.04 s` | `20.0 GB` / `0.19 GB` |
| `mlx-asm` MiniCPM-o 5.5 **NATIVE** (0-copy, 12 runs) | **`113.95`** `[113.55..117.91]` | `502.3 tok/s` (`87.0 ms`) | `2.59 s` | `1.41 GB` / `0.35 GB` |
| `mlx-asm` MiniCPM-o 5.5 **Q4A** (pure AR, 12 runs) | **`163.73`** `[163.50..164.59]` | `529.1 tok/s` (`82.2 ms`) | `8.31 s` | `19.58 GB` / `38.20 GB` |

On the 4-prompt coding suite (`max_tokens=512`), `mlx-asm --q4a` pure AR reaches **`163.73 tok/s`** (**2.57x faster** than `mlx_lm` `63.62 tok/s` and **+52.0% faster** than `nanoattention` `nano_raw_m1` `107.74 tok/s`, `0.66%` min-max spread across all 12 runs), and zero-copy `NATIVE` reaches **`113.95 tok/s`** (**+5.8% faster** than `nano_raw_m1` with `1.41 GB` physical RAM).

### Apple M5 MacBook Air (10-core GPU, 32 GB Unified RAM, macOS 26.6.2, Metal 4 SDK 27.3, AC Power 100%)

- **Protocol**: To avoid SSD swap on the 32 GB laptop (~17 GB OS/active), benchmarks ran strictly in-RAM on (a) real 1.00 GB Vision F16 and 602 MB Audio F16 towers and (b) an exact-width 4-layer (1/10th depth, 2.20 GB) MiniCPM-o 5.5 `Q4_K`/`Q6_K` GGUF (`D=2048, HK=16, HV=32, SD=128, n_heads=16, n_kv=2, hd=256, E=256 top8, n_ff=512`), measured in 5-repeat trials on idle M5 GPU (`1%` pre-flight utilization) alongside `/opt/homebrew/bin/llama-bench` (`ggml-metal` Metal 4 `mul_mm_tensor` + `fa_tensor`, `-fa 1 -r 5`) on the exact same 4-layer weights. Note: sustained multi-second bursts on the fanless M5 Air show expected thermal frequency scaling on trailing `pp2048` runs; both cold-burst and sustained numbers are reported honestly below.

| Workload (M5 Air, 4L exact-width / real towers, idle GPU) | `llama-bench` M4 (`-fa 1`) | Initial M4 (`85c2237`) | Final M3 (`--metal4 off`) | Final M4 (`--metal4 on`, `95c4d43`) | Verdict |
|---|---:|---:|---:|---:|---|
| **4L `pp512` Q4A (`--q4a`, tok/s)** | `9759.4 ± 52.1` | `8436.3` `[8322..8527]` | `3948.5` `[3745..4651]` | **`11,773.9`** `[11660..11831]` (`43.49 ms`) | **+20.6% vs `llama-bench` M4, +39.6% vs base M4, 2.98x M3** |
| **4L `pp2048` Q4A (`--q4a`, tok/s)** | `7476.4 ± 691.9` | n/a | `4146.2` `[3636..4398]` | **`8,093.1`** `[7092..8756]` (cold **`10,911.4`**) | **+8.2% warm / +45.9% cold vs `llama-bench` M4, 1.95x-2.63x M3** |
| **4L `tg128` Q4A (`--q4a`, tok/s)** | `450.37 ± 25.00` | `594.8` `[584.7..597.8]` | `634.43` `[613.8..641.7]` | **`644.68`** `[644.35..647.83]` | **+43.1% vs `llama-bench` M4, +8.4% vs base** |
| **4L `pp512` NATIVE (`Q4_K`/`Q6_K`)** | `9759.4 ± 52.1` | `5776.3` `[5743..5800]` | `4851.9` `[4494..4920]` | **`6,839.0`** `[6301..8183]` (cold **`8,222.3`**) | **+41.0% to +69.5% M4 vs M3, +42.3% cold vs base M4** |
| **4L `pp2048` NATIVE (`Q4_K`/`Q6_K`)** | `7476.4 ± 691.9` | n/a | `3901.2` `[3241..4075]` | **`6,433.7`** `[5802..6559]` | **+64.9% M4 vs M3** |
| **4L `tg128` NATIVE (`Q4_K`/`Q6_K`)** | `450.37 ± 25.00` | `509.9` `[499.2..520.0]` | `482.15` `[446.8..498.6]` | **`461.47`** `[436.8..469.0]` (cold **`525.1`**) | **+2.5% to +16.6% vs `llama-bench` M4** |
| **4L Batch `B=4` Q4A (`n=128`, agg)** | n/a | `1136.3` `[1133..1138]` | `1773.8` `[1630..1869]` | **`2,002.2`** `[1881..2123]` (cold **`2,116.9`**) | **+12.9% M4 vs M3, +76% to +86% vs base** |
| **4L Batch `B=8` Q4A (`n=128`, agg)** | n/a | `1274.3` `[1264..1285]` | `2673.6` `[2600..2763]` | **`3,008.0`** `[2605..3454]` (cold **`3,577.7`**) | **+12.5% M4 vs M3, 2.36x-2.81x vs base** |
| **Kernel Q4A `M=256` (`8192x2048`)** | n/a | `1.452 ms` (`5.92 TFLOP/s`) | `3.366 ms` (`2.55 TFLOP/s`) | **`0.994 ms`** (**`8.64 TFLOP/s`**) | **3.39x M4 INT8 vs M3, +45.9% vs base M4** |
| **Kernel Q4A `M=16` (`8192x2048`)** | n/a | n/a | `0.782 ms` (`0.69 TFLOP/s`) | **`0.078 ms`** (**`6.88 TFLOP/s`**) | **10.0x M4 vs M3** |
| **Kernel Q4A `M=4` (`8192x2048`)** | n/a | `0.125 ms` (`75.6 GB/s`) | `0.116 ms` (`81.3 GB/s`) | **`0.062 ms`** (**`151.4 GB/s`**) | **1.87x M4 vs M3 (98% LPDDR5X peak)** |
| **Real Vision `448x448 -> 64 tok` (1.0 GB F16)** | n/a | `222.51 ms` `[219.2..225.3]` | `260.66 ms` `[233.6..306.9]` | **`139.00 ms`** `[135.5..151.9]` | **1.88x M4 vs M3 (-46.7%), -37.5% vs base M4** |
| **Real Audio `5s mel -> 50 tok` (602 MB F16)** | n/a | `79.79 ms` (6s wav) | `75.61 ms` `[67.3..84.7]` | **`45.59 ms`** `[45.4..45.8]` | **1.66x M4 vs M3 (-39.7%)** |

## License and Attribution Notes

- Upstream [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) model weights and reference modeling code are released under the **Apache License 2.0 (`Apache-2.0`)**.
- The GGUF container format (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) follows GGML specifications (`MIT`).

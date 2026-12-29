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
   - Wired physical footprint is `1.42 GB` (`0.35 GB` RSS) in `NATIVE` mode.
   - In `Q4A` mode, all non-Q4A LLM slices (`tok_embd` plus ~4.5 MB of layer norm/SSM parameters) are copied into owned shared buffers so zero unused 21 GB `NoCopy` `mmap` windows exist, cutting cold TTFT by `13.7x` (`3042.9 ms -> 222.6 ms`) while keeping peak physical memory at `19.58 GB`.
2. **Strip-32 planar 4-bit `Q4A` weight layout (`--q4a`)**:
   - Repacks `Q4_K`/`Q6_K`/`Q8_0` matrices at load time into `[N_pad/32, ng, 32, 32B]` nibble strips plus `[N_pad/32, ng, 32]` `half2` scale/min headers (1 contiguous cache line for `dm`, 8 contiguous lines for `q`), enabling `half4` vectorized `dm` loads and branch-free K-loops across all Metal 3 and Metal 4 Q4A kernels.
   - Uses exact FP32 prescaled `q4a_dot16_ns` (`1, 1/16, 1/256, 1/4096`) for GEMV and 0-ULP IEEE-754 `0x3C00` nibble decoding (`deq16_q4a_h`) for tensor-core GEMM.
3. **GPU-pipelined Depth-2 decode + serial single-encoder fusion**:
   - **Depth-2 GPU command-buffer pipelining**: 4-slot 256B-aligned `b_tok_ring` (`submit_decode_cb` + `encode_llm_forward_ex`) overlaps command buffer `N+1` submission with command buffer `N` GPU execution, cutting host submit+sync overhead from `0.784 ms -> 0.021 ms` on M3 Ultra (`37x` lower) and `0.260 ms -> 0.054 ms` on M5 Air.
   - **`MTLDispatchTypeSerial` M=1 Q4A decode** (`MCPO_BARRIER` skipping explicit buffer barriers) paired with fused single-dispatch input projections (`mcpo_gdn_in_proj_q4a_nt1_rms`, `mcpo_gqa_qkv_q4a_nt1_rms` with deduplicated `q4a_nt1_rms_4r`), cutting dispatch+barrier bubble from `0.606 ms -> 0.227 ms` (`5.6%` of wall step) on M3 Ultra and `0.579 ms -> 0.093 ms` on M5 Air.
   - **Fused router+post_norm and router_topk+MoE**: Split-K=4 `mcpo_router_gemv_f16_m1_rms_sk4` computes router logits and writes `b_xn` concurrently (-40 `mcpo_rmsnorm` dispatches), and `mcpo_moe_gu_{q4a,q4_k,q8_0}_m1_rt` + Split-K=4 `mcpo_moe_gu_q4a_m1_rt_4r_sk4` fuse `router_topk` directly into MoE gate/up (-40 `router_topk` dispatches and barriers).
   - **Roofline-tuned M=1 kernels**: specialized `mcpo_gqa_1s_256_{16sg,8sg}` (register-promoted `q0/q1/a0/a1`, 512 thr on M3U / 256 thr on M5, `0.533 -> 0.100 ms` on M3U = `5.33x` faster), float4 64-TG `mcpo_gdn_conv_l2_step128` (`0.180 -> 0.091 ms`), 4-sg `mcpo_gdn_rec_dec128_fused` with FP16 `half4` `ssm_state`, zero-barrier 8-lane `simd_shuffle_xor` Split-K=4 `mcpo_ssm_out_q4a_nt1_{4r,2r}_sk4` (`0.370 -> 0.320 ms`), 3-sg expert-split `mcpo_moe_dn_add_q4a_e3`, 2-row/sg spill-free `mcpo_moe_gu_q4_k` (`2.616 -> 1.434 ms` on NATIVE), and 0-TG-mem `lm_head` (`n_parts=7760`, 256-thr `mcpo_argmax_stage2`, reaching `701.7 GB/s` = `91.7%` of M3 Ultra STREAM).
4. **Hardware RegMMA batch/verify (`M=2..8`) and deduplicated MoE**:
   - **RegMMA `simdgroup_half8x8 -> float8x8` `M=2..8` Q4A dense GEMM, deduplicated MoE, and LM-head argmax**: `mcpo_mm_q4a_nt8` / `mcpo_mm_q4a_nt8_32r`, `mcpo_mm_moe_{gu,dn}_dedup_q4a`, and `mcpo_mm_q4a_lm_argmax_s1`, lifting 35B `B=8` from `292.55` to **`586.52 agg tok/s`** (`2.00x` base, `73.3 tok/s/user`) and `B=4` from `235.12` to **`357.56 agg tok/s`** (`+52.1%` vs base, `89.4 tok/s/user`).
5. **Lossless SAM suffix speculative decoding (`--sam`, `--sam-k N`)**:
   - Integrates `src/ngram_sam.c` (`min_match=6`, `K=7` draft tokens, adaptive cooldown) with zero-copy read-only GDN verify and an async pipelined single-command-buffer 30-layer parallel GDN commit, preserving 100% greedy token parity (`313/313` Q4A, `315/315` NATIVE, `384/384` Q4A TTLCache).
6. **Architecture-tuned GDN prefill and full Metal 4 (`src/metal/minicpmo_metal4.metal`)**:
   - **GDN prefill recurrence**: high-occupancy `4r_4sg_ch16` (`256` TGs, `9.1 KB` TG mem, `half4` staged `q/k`) for 60-core M3 Ultra and `8r_4sg_ch32` (`128` TGs, `20.25 KB` TG mem) for 10-core Apple M5 Metal 4, paired with 16-token sliding-window `float4`-coalesced `mcpo_gdn_conv_l2_pf128`.
   - **Full Metal 4 suite on macOS 26+ Apple M5** (runtime-gated via `mcpo_m4_layout_probe` and `mcpo_m4_layout_probe_i8`, `--metal4 auto|on|off`):
     - **Zero-spill inlined INT8 `matmul2d<int8_t, int8_t, int32_t>` Q4A prefill (`M >= 32`)**: uses `32x32x32` cooperative tiles for dense GEMMs, shared-expert projections, and `cnt > 16` MoE buckets, and `16x32x32` tiles for `cnt <= 16` MoE buckets (`mcpo_m4_i8_gemm_q4a`, `mcpo_m4_i8_pf_{shexp,moe}_{gu,dn}_q4a`). Reaches **`18.33 TFLOP/s` (`0.469 ms`)** on `M=256 8192x2048` (`78.9%` of M5's `23.23 TOP/s` INT8 ceiling) and **`19,715.8 tok/s`** on `pp512` (`2.02x` `llama-bench` M4, `3.06x` Metal 3).
     - **FP16 `32x128` 2-fragment `D0+D1` `matmul2d(16, 32, 16)` dense GEMMs & cached-scale `Q4_K`/`Q6_K`/`Q8_0`** + split-simdgroup MoE prefill + fused shared-expert prefill epilogues + **`M=2..8` Metal 4 dense (`151.8 GB/s` at `M=4`), dedup-MoE, and LM-head argmax**.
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
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a --bench-roofline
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
   - `Q4A` Metal 4 FP16 vs Metal 3: prefill `cos=1.000000`, decode `cos=1.000000`; `M=32` INT8 `32x32x32`/`16x32x32` `matmul2d` vs Metal 3: prefill `cos=0.998220` (`argmax=(37,37)`), decode `cos=0.998167` (`argmax=(29,29)`).
   - Multi-chunk GDN prefill parity (`69` tokens single-shot vs `23+46` split vs `69x` decode): `cos=1.000000` (`max_err=2.43e-4`).
   - Vision ViT + merger + resampler Metal vs CPU: `cos=1.000000` (`max_err=4.2e-4` M3U, `5.2e-4` M5 M4).
   - Audio Whisper + projector + AvgPool1d(5) Metal vs CPU: `cos=1.000000` (`max_err=1.4e-4` M3U, `1.5e-4` M5 M4).
   - Multi-user batch `B=4` determinism and `SAM` 64/64 exact parity: PASS on M3 Ultra and M5 Air.
3. **Real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` parity**:
   - Prompt `"Explain quantum entanglement in one short paragraph."` (64 generated tokens): **64/64 exact token match** across every optimization iteration (before vs after roofline audit on both `Q4A` and `NATIVE`).
   - Raw prompt `"The capital of France is"` (32 tokens) and chat prompt `"Explain Mixture-of-Experts in one sentence."` (greedy to EOS): **100% exact token match** (`NATIVE` vs `llama.cpp`).
   - Multi-user batch `B=4`/`B=8` vs `B=1` on real 35B `Q4A`: **32/32 exact match** across all streams.
   - Lossless `--sam` vs AR on Python code refactoring (real 35B): **313/313 exact match** (`Q4A`), **315/315 exact match** (`NATIVE`), and **384/384 exact match** (`Q4A` TTLCache edit).

## Hardware Roofline Audit (Before vs After)

Measured via `--bench-roofline` (`mcpo_metal_bench_roofline`), which benchmarks empirical STREAM copy bandwidth (256 MB float4 copy on M3 Ultra, 64 MB on M5 Air), empirical peak FP16/INT8 `matmul2d` compute, active bytes moved and FLOPs per token, isolated per-phase GPU timings, GPU dispatch+barrier bubble, host submit+sync latency, and end-to-end `M=1` decode (`ctx=128`) and `M=512` prefill ceilings.

### Theoretical Ceilings

| Metric | Apple M3 Ultra (60-core GPU, Metal 3, 35B 40L) | Apple M5 Air (10-core GPU, Metal 4, 4L exact-width) |
|---|---:|---:|
| **Spec memory BW / Empirical STREAM** | `800.0 GB/s` / `765.5 GB/s` (`95.7%` spec) | `153.6 GB/s` / `124.5 GB/s` (`81.1%` spec) |
| **Empirical Peak Compute** | `17.87 TFLOP/s` FP16 (`simdgroup_half8x8`) | `13.16 TFLOP/s` FP16 / `23.23 TOP/s` INT8 (`matmul2d`) |
| **Decode `M=1` Active Traffic (`ctx=128`)** | `1,772.18 MB` (Q4A) / `2,014.02 MB` (NATIVE) | `149.81 MB` (Q4A) / `169.01 MB` (NATIVE) |
| **Decode `M=1` FLOPs & Arithmetic Intensity** | `6.007 GFLOP` (`AI=3.39` Q4A / `2.98` NAT, **memory-bound**) | `0.503 GFLOP` (`AI=3.36` Q4A / `2.98` NAT, **memory-bound**) |
| **Decode Theoretical Max (Q4A, Spec / STREAM)** | `2.215 ms` (`451.4 tok/s`) / `2.315 ms` (`432.0 tok/s`) | `0.975 ms` (`1,025.3 tok/s`) / `1.203 ms` (`831.0 tok/s`) |
| **Decode Theoretical Max (NATIVE, Spec / STREAM)** | `2.518 ms` (`397.2 tok/s`) / `2.631 ms` (`380.1 tok/s`) | `1.100 ms` (`908.8 tok/s`) / `1.357 ms` (`736.7 tok/s`) |
| **Prefill `M=512` Total FLOPs / Compute Ceiling** | `2.566 TFLOP` / `143.59 ms` (`3,566 tok/s` @ `17.87 TF/s`) | `0.257 TFLOP` / `11.04 ms` (`46,369 tok/s` @ `23.23 TOP/s` INT8) |

### M3 Ultra (35B, 40 Layers, Metal 3) Decode Roofline: Before (`2efcc9c`) vs After (`f087f5c`)

| Phase (`M=1`, `ctx=128`, 35B Q4A) | Active MB | Before (`2efcc9c`) ms / GB/s | After (`f087f5c`) ms / GB/s | % Spec / % STREAM | Speedup |
|---|---:|---:|---:|---:|---:|
| `embed (1L)` | `0.01` | `0.005 ms` (`1.8 GB/s`) | `0.005 ms` (`1.9 GB/s`) | `0.2%` / `0.2%` | `1.00x` |
| `gdn_in_proj(qkv+g+ba)` | `432.54` | `0.860 ms` (`503.0 GB/s`) | **`0.840 ms` (`514.8 GB/s`)** | `64.3%` / `67.2%` | `1.02x` |
| `gdn_conv_step128` | `11.80` | `0.180 ms` (`65.4 GB/s`) | **`0.091 ms` (`129.3 GB/s`)** | `16.2%` / `16.9%` | **`1.98x`** |
| `gdn_rec_fused(state RW)` | `64.88` | `0.205 ms` (`316.9 GB/s`) | **`0.197 ms` (`329.8 GB/s`)** | `41.2%` / `43.1%` | `1.04x` |
| `gdn_ssm_out` | `141.56` | `0.370 ms` (`382.5 GB/s`) | **`0.320 ms` (`442.8 GB/s`)** | `55.3%` / `57.8%` | **`1.16x`** |
| `gqa_qkv_proj` | `106.17` | `0.204 ms` (`520.2 GB/s`) | **`0.193 ms` (`549.7 GB/s`)** | `68.7%` / `71.8%` | `1.06x` |
| `gqa_qk_rope_kv` | `0.37` | `0.058 ms` (`6.4 GB/s`) | **`0.051 ms` (`7.2 GB/s`)** | `0.9%` / `0.9%` | `1.14x` |
| `gqa_sdpa_gate(ctx=128)` | `2.64` | `0.533 ms` (`5.0 GB/s`) | **`0.100 ms` (`26.4 GB/s`)** | `3.3%` / `3.4%` | **`5.33x`** |
| `gqa_attn_o` | `47.19` | `0.106 ms` (`445.2 GB/s`) | **`0.090 ms` (`524.3 GB/s`)** | `65.5%` / `68.5%` | **`1.18x`** |
| `router_m1+post_norm` (was +`router_topk`) | `42.11` | `0.479 ms` (`0.301+0.178`) | **`0.206 ms` (`204.7 GB/s`)** | `25.6%` / `26.7%` | **`2.33x`** |
| `moe_gu+topk (8+1 exp)` | `424.67` | `0.798 ms` (`532.5 GB/s`) | `0.801 ms` (`530.0 GB/s`, incl. topk) | `66.2%` / `69.2%` | fused topk |
| `moe_dn (8+1 exp)` | `212.34` | `0.516 ms` (`411.7 GB/s`) | **`0.487 ms` (`436.1 GB/s`)** | `54.5%` / `57.0%` | `1.06x` |
| `lm_head+rms+argmax2` | `285.92` | `0.474 ms` (`603.8 GB/s`) | **`0.407 ms` (`701.7 GB/s`)** | **`87.7%` / `91.7%`** | **`1.16x`** |
| `dispatch+barrier bubble` | n/a | `0.376 ms` (`6.3%` wall) | **`0.227 ms` (`5.6%` wall)** | n/a | **`1.66x`** |
| `host submit+sync` | n/a | `0.784 ms` (`13.2%` wall) | **`0.021 ms` (`0.5%` wall)** | n/a | **`37.3x`** |
| **E2E GPU Step (Q4A, `ctx=128`)** | **`1,772.18`** | `5.163 ms` (`193.69 tok/s`, `343.2 GB/s`) | **`4.015 ms` (`249.07 tok/s`, `441.4 GB/s`)** | **`55.2%` / `57.7%`** | **`+28.6%`** |
| **E2E Wall Step (Q4A, `ctx=128`)** | **`1,772.18`** | `5.947 ms` (`168.15 tok/s`, `298.0 GB/s`) | **`4.036 ms` (`247.77 tok/s`, `439.1 GB/s`)** | **`54.9%` / `57.4%`** | **`+47.4%`** |
| **E2E Wall Step (NATIVE, `ctx=128`)** | **`2,014.02`** | `8.341 ms` (`119.89 tok/s`, `241.5 GB/s`) | **`7.114 ms` (`140.56 tok/s`, `283.1 GB/s`)** | **`35.4%` / `37.0%`** | **`+17.2%`** |

- **Why M3 Ultra's remaining gap to `765.5 GB/s` STREAM (`439.1` vs `765.5 GB/s`) is an architectural launch-granularity floor**: on the single monolithic `285.9 MB` dispatch (`lm_head`), our engine already achieves **`701.7 GB/s` (`91.7%` of STREAM)**, and on `M=512` prefill dense GEMMs it achieves **`15.58 TFLOP/s` (`87.2%` of empirical FP16 compute peak)** and **`11.06 TFLOP/s` E2E (`61.9%` of peak, `2,206 tok/s`)**. Across the 40-layer M=1 decode loop, however, data dependencies require ~400 sequential small dispatches averaging `3.7 MB` per launch across a dual-die 60-core GPU, where `2.5 to 5 us` of cross-die wave ramp/drain per launch accounts for the gap between `~520 GB/s` per-layer GEMVs and `702 GB/s` monolithic `lm_head`.

### Apple M5 Air (4L Exact-Width, Metal 4) Roofline: Before (`2efcc9c`) vs After (`f087f5c`)

| Workload / Phase (Apple M5, Metal 4, 4L) | Active MB / TFLOP | Before (`2efcc9c`) | After (`f087f5c`) | % Spec / % Empirical Peak | Speedup |
|---|---:|---:|---:|---:|---:|
| **Q4A Decode E2E GPU (`ctx=128`)** | `149.81 MB` | `2.040 ms` (`490.2 tok/s`, `73.4 GB/s`) | **`0.994 ms` (`1,006.3 tok/s`, `150.8 GB/s`)** | **`98.1%` spec / `121.1%` STREAM** (SLC-assisted) | **`2.05x`** |
| **Q4A Decode E2E Wall (`ctx=128`)** | `149.81 MB` | `2.300 ms` (`434.8 tok/s`, `65.1 GB/s`) | **`1.048 ms` (`954.4 tok/s`, `143.0 GB/s`)** | **`93.1%` spec / `114.8%` STREAM** | **`2.19x`** |
| **Q4A Decode bubble / host sync** | n/a | `0.579 ms` / `0.260 ms` | **`0.093 ms` / `0.054 ms`** | `8.8%` / `5.1%` of Wall step | **`6.2x` / `4.8x`** |
| **NATIVE Decode E2E Wall (`ctx=128`)** | `169.01 MB` | `2.766 ms` (`361.5 tok/s`, `61.1 GB/s`) | **`1.453 ms` (`688.5 tok/s`, `116.4 GB/s`)** | **`75.8%` spec / `93.5%` STREAM** | **`1.90x`** |
| **Q4A Prefill `M=512` E2E GPU (M4 INT8)** | `0.257 TFLOP` | `43.17 ms` (`11,859 tok/s`, `5.94 TF/s`) | **`25.57 ms` (`20,025 tok/s`, `10.03 TF/s`)** | **`43.2%` INT8 peak / `76.2%` FP16 peak** | **`1.69x`** |
| **Q4A Prefill `M=512` Dense GEMM phase** | `0.134 TFLOP` | `15.95 ms` (`8.37 TF/s`) | **`7.83 ms` (`17.05 TFLOP/s`)** | **`73.4%` of `23.23 TOP/s` INT8 peak** | **`2.04x`** |
| **Q4A Prefill `M=512` MoE phase (256 exp)** | `0.116 TFLOP` | `16.20 ms` (`7.16 TF/s`) | **`10.70 ms` (`10.84 TFLOP/s`)** | Memory-bound (`avg 16 tok/exp`, `AI=56.9`), SLC-boosted | **`1.51x`** |
| **Q4A Prefill `M=512` GDN / GQA / bubble** | `0.007 TFLOP` | `6.03 ms` (`0.95+4.48+0.60`) | **`4.98 ms` (`0.78+3.71+0.49`) + `2.05 ms` other** | `gqa_pf_8h` `4.39 TF/s` | `1.21x` |
| **NATIVE Prefill `M=512` E2E GPU (M4 FP16)** | `0.257 TFLOP` | `62.6+ ms` (`<8,200 tok/s`) | **`52.99 ms` (`9,662 tok/s`, `4.84 TF/s`)** | **`36.8%` of `13.16 TF/s` FP16 peak** | **`1.18x+`** |

## Verified End-to-End Benchmarks

### Apple M3 Ultra (Mac Studio, 60-core GPU, 96 GB Unified RAM, macOS 15.6, Metal 3.2)

- **Protocol**: Repeated trials (`5` to `12` runs per arm) on real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` (21.15 GB), reporting median and `[min..max]` range on idle GPU. Live Studio services (Qwen4 8081, nemo-speech 8096, EmbeddingGemma-2) remained untouched and healthy.

| Workload (M3 Ultra, 35B `MiniCPM-o-5_5-Q4_K_M.gguf`) | `llama-bench` (`-fa 1`) | Initial Port (`85c2237`) | Pre-Audit (`95c4d43`) | Final (`f087f5c`) | Verdict (Final vs Initial / `llama-bench`) |
|---|---:|---:|---:|---:|---|
| **`tg128` Q4A (pure AR, tok/s)** | `106.03` `[80.65..106.72]` | `142.71` `[142.22..144.38]` | `171.36` `[167.72..173.41]` | **`249.27`** `[249.13..250.16]` | **+74.7% vs init, +45.5% vs pre-audit, 2.35x `llama-bench`** |
| **`tg128` NATIVE (0-copy, tok/s)** | `106.03` `[80.65..106.72]` | `105.09` `[104.90..105.39]` | `114.51` `[114.46..115.87]` | **`133.54`** `[133.01..134.93]` | **+27.1% vs init, +25.9% vs `llama-bench`** |
| **`pp512` Q4A (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2177.8` `[2174.7..2178.4]` | `2206.8` `[2205.2..2208.7]` | **`2199.1`** `[2195.8..2202.6]` | **+12.5% vs `llama-bench`** (`TTFT 232.8 ms`, `11.06 TF/s`) |
| **`pp512` NATIVE (tok/s)** | `1954.4` `[1870.0..1955.3]` | `2055.4` `[2054.2..2056.5]` | `2091.1` `[2088.2..2091.6]` | **`2094.0`** `[2090.7..2096.3]` | **+7.1% vs `llama-bench`** (`TTFT 244.5 ms`, `10.53 TF/s`) |
| **`pp2048` Q4A (tok/s)** | `1922.2` `[1842.0..1922.9]` | `2055.0` `[2053.3..2058.3]` | `2074.4` `[2072.6..2075.4]` | **`2076.1`** `[2073.9..2077.8]` | **+8.0% vs `llama-bench`** (`TTFT 986.5 ms`) |
| **`pp2048` NATIVE (tok/s)** | `1922.2` `[1842.0..1922.9]` | n/a | `1984.5` `[1982.0..1985.8]` | **`1988.1`** `[1985.2..1988.4]` | **+3.4% vs `llama-bench`** (`TTFT 1030.1 ms`) |
| **Batch `B=4` Q4A (`n=128`, agg tok/s)** | n/a | `235.12` `[234.83..235.53]` | `315.02` `[314.93..316.69]` | **`357.56`** `[356.90..358.15]` | **+52.1% vs init** (`89.39 tok/s/user`) |
| **Batch `B=8` Q4A (`n=128`, agg tok/s)** | n/a | `292.55` `[292.13..293.15]` | `529.26` `[528.27..533.39]` | **`586.52`** `[586.25..587.17]` | **2.00x vs init** (`73.32 tok/s/user`) |
| **Code-edit `--sam` Q4A (`313/313` exact)** | n/a | `155.24` (AR) | `254.45` (`acc=3.43`) | **lossless SAM verified** | **100% lossless suffix drafting** |
| **Vision `448x448 -> 64 tok` (1.0 GB F16)** | n/a | `55.83 ms` `[55.78..55.97]` | `55.98 ms` `[55.89..56.11]` | **`55.98 ms`** | steady |
| **Audio `5s mel -> 50 tok` (602 MB F16)** | n/a | `25.95 ms` (6s wav) | `22.44 ms` `[22.43..22.46]` | **`22.44 ms`** | steady |
| **Load time / Peak phys (RSS)** | n/a | `2.73 s` / `1.34 GB` (NAT) | `2.39-3.83 s` / `1.41 GB` (NAT) | **`2.43 s` / `1.42 GB` (NAT)** | **`4.09 s` / `19.58 GB` (Q4A)** |

#### `nanoattention` 4-Prompt Coding Suite (`lru_cache`, `json_parser`, `sql_engine`, `diff_patch`, greedy, M3 Ultra)

Reference rows for `mlx_lm` and `nanoattention` (`nano_raw_m1`, non-speculative base AR) come from `nanoattention-bench/decode_bench_results.json` on the identical 40-layer 35B-A3B 4-bit backbone on the same M3 Ultra GPU and 4 prompts (`ctx=4096`, `max_tokens=512`).

| Engine (M3 Ultra, 4 coding prompts) | Decode median (tok/s) | Prefill / TTFT | Load time | Peak phys / RSS |
|---|---:|---:|---:|---:|
| `mlx_lm` 4-bit (`decode_bench_results.json`, `n=512`) | `63.62` `[63.45..63.79]` | `463.0 tok/s` (`116.6 ms`) | `5.35 s` | `31.0 GB` / `28.05 GB` |
| `nanoattention` `nano_raw_m1` 4-bit (`n=512`, base AR) | `107.74` `[107.02..108.68]` | `890.9 tok/s` (`59.5 ms`) | `15.04 s` | `20.0 GB` / `0.19 GB` |
| `mlx-asm` MiniCPM-o 5.5 **NATIVE** (`n=512`, 12 runs) | **`134.35`** `[134.15..134.91]` | `505.4 tok/s` (`86.4 ms`) | `2.43 s` | `1.42 GB` / `0.35 GB` |
| `mlx-asm` MiniCPM-o 5.5 **NATIVE** (`n=128`, 12 runs) | **`139.60`** `[139.04..140.32]` | `506.8 tok/s` (`86.4 ms`) | `2.41 s` | `1.42 GB` / `0.35 GB` |
| `mlx-asm` MiniCPM-o 5.5 **Q4A** (`n=512`, 12 runs, pure AR) | **`234.14`** `[233.84..234.77]` | `529.0 tok/s` (`81.9 ms`) | `4.09 s` | `19.58 GB` / `38.20 GB` |
| `mlx-asm` MiniCPM-o 5.5 **Q4A** (`n=128`, 12 runs, pure AR) | **`247.68`** `[244.93..248.67]` | `530.7 tok/s` (`81.7 ms`) | `3.99 s` | `19.59 GB` / `38.20 GB` |

On the exact `max_tokens=512` 4-prompt coding suite, `mlx-asm --q4a` pure AR reaches **`234.14 tok/s`** (`0.40%` min-max spread across 12 runs: **3.68x faster** than `mlx_lm` `63.62 tok/s` and **2.17x faster** than `nanoattention` `nano_raw_m1` `107.74 tok/s`), and zero-copy `NATIVE` reaches **`134.35 tok/s`** (**+24.7% faster** than `nano_raw_m1` with `1.42 GB` physical RAM). At `n=128` (within the 1-split `ctx<=256` GQA fast path), pure AR reaches **`247.68 tok/s`**.

### Apple M5 MacBook Air (10-core GPU, 32 GB Unified RAM, macOS 26.6.2, Metal 4 SDK 27.3, AC Power 100%)

- **Protocol**: In-RAM 5-repeat trials on idle GPU using (a) real 1.00 GB Vision F16 and 602 MB Audio F16 towers and (b) an exact-width 4-layer (1/10th depth, 2.20 GB) MiniCPM-o 5.5 `Q4_K`/`Q6_K` GGUF (`D=2048, HK=16, HV=32, SD=128, n_heads=16, n_kv=2, hd=256, E=256 top8, n_ff=512`), alongside `/opt/homebrew/bin/llama-bench` (`ggml-metal` Metal 4 `mul_mm_tensor` + `fa_tensor`, `-fa 1 -r 5`) on the exact same 4-layer weights.

| Workload (M5 Air, 4L exact-width / real towers, idle GPU) | `llama-bench` M4 (`-fa 1`) | Initial M4 (`85c2237`) | Final M3 (`--metal4 off`) | Final M4 (`--metal4 on`, `f087f5c`) | Verdict |
|---|---:|---:|---:|---:|---|
| **4L `pp512` Q4A (`--q4a`, tok/s)** | `9759.4 ± 52.1` | `8436.3` `[8322..8527]` | `6442.7` `[6399..6443]` | **`19,715.8`** `[19379..19876]` (`25.97 ms`) | **2.02x `llama-bench` M4, 2.34x init M4, 3.06x M3** |
| **4L `pp2048` Q4A (`--q4a`, tok/s)** | `7476.4 ± 691.9` | n/a | `5933.9` `[5931..5942]` | **`18,833.9`** `[18769..18896]` (`108.74 ms`) | **2.52x `llama-bench` M4, 3.17x M3** |
| **4L `tg128` Q4A (`--q4a`, tok/s)** | `450.37 ± 25.00` | `594.8` `[584.7..597.8]` | `834.53` `[830.9..837.8]` | **`839.18`** `[833.37..842.83]` | **+86.3% vs `llama-bench` M4, +41.1% vs init** |
| **4L `pp512` NATIVE (`Q4_K`/`Q6_K`)** | `9759.4 ± 52.1` | `5776.3` `[5743..5800]` | `6249.1` `[6241..6251]` | **`9,640.2`** `[9540..9652]` (`53.11 ms`) | **+54.3% M4 vs M3, +66.9% vs init M4** |
| **4L `pp2048` NATIVE (`Q4_K`/`Q6_K`)** | `7476.4 ± 691.9` | n/a | `3901.2` `[3241..4075]` | **`9,646.2`** `[9636..9648]` (`212.31 ms`) | **+29.0% vs `llama-bench` M4, 2.47x M3** |
| **4L `tg128` NATIVE (`Q4_K`/`Q6_K`)** | `450.37 ± 25.00` | `509.9` `[499.2..520.0]` | `482.15` `[446.8..498.6]` | **`669.81`** `[666.69..672.15]` | **+48.7% vs `llama-bench` M4, +31.4% vs init** |
| **4L Batch `B=4` Q4A (`n=128`, agg)** | n/a | `1136.3` `[1133..1138]` | `1773.8` `[1630..1869]` | **`2,547.73`** `[2523..2549]` (`636.9/user`) | **2.24x vs init** |
| **4L Batch `B=8` Q4A (`n=128`, agg)** | n/a | `1274.3` `[1264..1285]` | `3659.6` `[3655..3663]` | **`4,167.32`** `[4164..4169]` (`520.9/user`) | **+13.9% M4 vs M3, 3.27x vs init** |
| **Kernel Q4A `M=256` (`8192x2048`)** | n/a | `1.452 ms` (`5.92 TF/s`) | `3.366 ms` (`2.55 TF/s`) | **`0.469 ms`** (**`18.33 TFLOP/s`**) | **7.18x M4 INT8 vs M3, 78.9% of 23.23 TOP/s peak** |
| **Kernel Q4A `M=16` (`8192x2048`)** | n/a | n/a | `0.782 ms` (`0.69 TF/s`) | **`0.077 ms`** (**`6.95 TFLOP/s`**) | **10.1x M4 vs M3** |
| **Kernel Q4A `M=4` (`8192x2048`)** | n/a | `0.125 ms` (`75.6 GB/s`) | `0.116 ms` (`81.3 GB/s`) | **`0.062 ms`** (**`151.8 GB/s`**) | **1.87x M4 vs M3 (`98.8%` spec LPDDR5X peak)** |
| **Real Vision `448x448 -> 64 tok` (1.0 GB F16)** | n/a | `222.51 ms` `[219.2..225.3]` | `260.66 ms` `[233.6..306.9]` | **`139.00 ms`** `[135.5..151.9]` | **1.88x M4 vs M3 (-46.7%), -37.5% vs init M4** |
| **Real Audio `5s mel -> 50 tok` (602 MB F16)** | n/a | `79.79 ms` (6s wav) | `75.61 ms` `[67.3..84.7]` | **`45.59 ms`** `[45.4..45.8]` | **1.66x M4 vs M3 (-39.7%)** |

## License and Attribution Notes

- Upstream [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) model weights and reference modeling code are released under the **Apache License 2.0 (`Apache-2.0`)**.
- The GGUF container format (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) follows GGML specifications (`MIT`).

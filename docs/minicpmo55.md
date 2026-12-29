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

1. **Zero-copy multi-window GGUF `mmap` + `MTLResidencySet`**: Maps 21+ GB GGUFs into page-aligned shared buffers (splitting cleanly around Metal's per-buffer size limit) pinned via `MTLResidencySet` on macOS 15+. Wired physical footprint is `1.34 GB` (`0.58 GB` RSS) in `NATIVE` mode.
2. **Optional planar 4-bit `Q4A` weight repacking (`--q4a`)**: Repacks `Q4_K`/`Q6_K`/`Q8_0` matrices at load time into planar group-64 affine 4-bit blocks (`uint2` nibbles + `half2` scale/min) with branchless `q4a_dot16_ns` (`1, 1/16, 1/256, 1/4096` exact FP32 prescaling) for GEMV and 0-ULP IEEE-754 `0x3C00` nibble decoding (`deq16_q4a_h`) for tensor-core GEMM.
3. **Concurrent single-command-buffer execution**: Uses `MTLDispatchTypeConcurrent` with explicit `MTLBarrierScopeBuffers` barriers across the LLM, Vision, and Audio graphs so independent projections (`attn_qkv || attn_gate || gdn_ba_proj`, `Q || K || V`, `moe_bucket || shexp_gu`, `pf_moe_dn || shexp_dn`, `gdn_conv_commit || gdn_rec_pf128`) overlap on GPU.
4. **Bandwidth-tuned decode kernels (`M=1` and `B=2..8`)**:
   - Zero-spill `NT=1` specializations for `Q4A` (4 rows/sg, 64 thr/TG), `Q6_K` (4 rows/sg, 64 thr/TG with precomputed `-32 * (x0 + x1)` offset), and `Q4_K` (2 rows/sg, 128 thr/TG with branch-minimized `ushort` scale unpack).
   - Fused `mcpo_lm_argmax_*_nt1` (`960` threadgroups, 4 rows/sg, 64 thr/TG) avoiding writing 1 MB logits during greedy decode (`1L_lm_head` reduced from `1.42 ms` to `0.61 ms` in Q4A and `1.66 ms` to `1.04 ms` in NATIVE).
   - Slot-staggered `mcpo_moe_dn_add_q4a` (paired 2-slot prefetch) and `mcpo_moe_dn_add_q6_k` (`512` TGs), single-simdgroup zero-barrier `mcpo_router_topk`, and fused `mcpo_gdn_ba_proj` (alpha + beta + sigmoid + softplus in one dispatch).
   - Expert deduplication (`mcpo_moe_dedup_small` + indirect dispatch) for multi-user batched decode `B=2..8`.
5. **High-throughput prefill (`MCPO_PF_CHUNK=512`)**:
   - Single-chunk 512-token pass reads the 256-expert MoE tables once instead of twice.
   - Indirect work-tile bucketed MoE (`MOE_MT=32`, 32x32x32 swizzled `simdgroup_matrix` GEMMs) plus swizzled 64x64x32 dense GEMMs (`Q4A`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`).
   - 8-head tensor-core FlashAttention (`mcpo_pf_gqa_8h_m3`) for Full GQA layers (`n_heads=16, n_kv=2, hd=256`), token-parallel `mcpo_gdn_conv_l2_pf_par`, and 16-token threadgroup-staged `mcpo_gdn_rec_pf128`.
6. **Runtime-gated Metal 4 `matmul2d` path (`src/metal/minicpmo_metal4.metal`)**:
   - Automatically compiled and probed at init (`mcpo_m4_layout_probe`) on macOS 26+ Apple M5 (`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`), with `--metal4 auto|on|off` control.
   - Uses `mpp::tensor_ops::matmul2d(16, 32, 16)` with split-K (`mcpo_m4_gemm_q4a_sk` for `M <= 32`), full-K `Q4A`/`F16` GEMMs, split-K bucketed MoE (`mcpo_m4_pf_moe_gu_q4a`), and smart `M <= 64` gating for native `Q4_K`/`Q6_K`.

## Build and Usage

```bash
make minicpmo
make test-minicpmo
```

CLI examples (macOS Metal 3/4 or Linux CPU via `--cpu`):

```bash
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf -p "Explain Mixture-of-Experts in two sentences." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a -p "Write a thread-safe LRU cache in Python." -n 512
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --vision MiniCPM-o-5_5-vision-F16.gguf --image photo.ppm -p "Describe this image." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --audio MiniCPM-o-5_5-audio-F16.gguf --wav speech.wav -p "Transcribe the audio." -n 128
./build/minicpmo-cli -m MiniCPM-o-5_5-Q4_K_M.gguf --q4a --bench-pp 512 --bench-tg 128 --bench-batch 4 --bench-nano --repeats 5
```

## Accuracy and Parity Verification

All tests passed with 0 compiler warnings on Linux x86-64, Apple M3 Ultra (Metal 3), and Apple M5 (Metal 4):

1. **PyTorch / HuggingFace `transformers 5.3.0` (`Qwen3_5MoeForCausalLM`) parity** (`tools/verify_minicpmo_pytorch.py`, exact MiniCPM-o 5.5 head geometry `n_heads=16, n_kv_heads=2, head_dim=256, rope_dim=64, sd=128`, 4 layers: 3 GDN + 1 Full Attn, 16-token prefill + KV/GDN cached decode step):
   - **C11 CPU vs PyTorch FP32**: prefill `cos=1.000000` (`max_err=2.25e-5`), decode `cos=1.000000` (`max_err=9.42e-6`), exact argmax match (`18`, `17`).
   - **Apple M3 Ultra Metal 3 vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.79e-3`), decode `cos=1.000000` (`max_err=3.06e-3`), exact argmax match.
   - **Apple M5 Metal 4 (`m4=1`) vs PyTorch FP32**: prefill `cos=0.999999` (`max_err=4.49e-3`), decode `cos=0.999999` (`max_err=3.11e-3`), exact argmax match.
2. **Synthetic quantized & omni-modal unit tests (`tests/test_minicpmo.c`)**:
   - `Q4_K/Q6_K` Metal vs CPU: prefill `cos=0.999989`, decode `cos=0.999991` (M3 Ultra) / `0.999992` (M5 M4).
   - `Q8_0` Metal vs CPU: prefill `cos=0.999995`, decode `cos=0.999995`.
   - `Q4A` Metal 4 vs Metal 3: prefill `cos=1.000000`, decode `cos=1.000000`.
   - Vision ViT + merger + resampler Metal vs CPU: `cos=1.000000` (`max_err=4.2e-4`).
   - Audio Whisper + projector + AvgPool1d(5) Metal vs CPU: `cos=1.000000` (`max_err=1.4e-4`).
   - Multi-user batch `B=4` determinism: PASS across all hosts.
3. **Real 35B `MiniCPM-o-5_5-Q4_K_M.gguf` parity vs `llama.cpp` (`llama-completion --no-conversation -fa on --temp 0`)**:
   - Raw prompt `"The capital of France is"` (32 tokens): **32/32 tokens 100% character-for-character identical** (`NATIVE` vs `llama.cpp`).
   - Chat prompt `"Explain Mixture-of-Experts in one sentence."` (full MiniCPM-o 5.5 `<|im_start|>`/`<think>` template, greedy to EOS): **100% character-for-character identical to EOS** (`NATIVE` vs `llama.cpp`).
   - Real end-to-end Vision (`example1.jpg` -> 64 tokens -> 35B LLM): accurately read the product label, production date (`August 4, 2023`), and batch number (`0101`).
   - Real end-to-end Audio (`user_audio.wav` -> 60 tokens -> 35B LLM): accurately transcribed the Mandarin utterance.

## Verified Benchmarks

### Apple M3 Ultra (Mac Studio, 60-core GPU, 96 GB Unified RAM, macOS 15.6, Metal 3.2)

- **Protocol**: 5 strictly interleaved trials (`llama-bench -fa 1`, `minicpmo-cli NATIVE`, `minicpmo-cli --q4a`) on `MiniCPM-o-5_5-Q4_K_M.gguf` (21.15 GB), reporting median and `[min..max]` range. Live Studio services (Qwen4 8081, EmbeddingGemma-2 11436, nemo-speech 8096) remained untouched and healthy; Trial 1 `llama-bench` caught a brief background spike (`80.65` on `tg128`), while Trials 2 to 5 were steady at `105.26..106.72 tok/s`.
- **Limiter**: Single-stream `M=1` decode is memory-bandwidth-bound across ~1.58 GB active weights per token (`Q4A`: `40L_dense_proj=1.77 ms`, `40L_moe_gu=1.13 ms`, `40L_moe_dn=0.98 ms`, `40L_router+topk=0.85 ms`, `30L_gdn_core=0.83 ms`, `1L_lm_head=0.61 ms`; aggregate effective bandwidth ~230 GB/s across ~140 barriers/tok, peaking at `517 GB/s` on single dense `Q4A` GEMV vs 800 GB/s hardware roof).

| Workload (5 interleaved trials) | `llama-bench` (`-fa 1`, Metal) | `mlx-asm` NATIVE (`Q4_K_M`, 0-copy) | `mlx-asm` Q4A (`--q4a`) | Verdict (`Q4A` vs `llama-bench`) |
|---|---:|---:|---:|---|
| **`pp512` (tok/s)** | `1954.4` `[1870.0..1955.3]` | **`2055.4`** `[2054.2..2056.5]` (`+5.2%`) | **`2177.8`** `[2174.7..2178.4]` (`TTFT 235.1 ms`) | **faster (+11.4%)** |
| **`pp2048` (tok/s)** | `1922.2` `[1842.0..1922.9]` | **`1951.3`** `[1950.7..1952.5]` (`+1.5%`) | **`2055.0`** `[2053.3..2058.3]` (`TTFT 996.6 ms`) | **faster (+6.9%)** |
| **`tg128` (tok/s)** | `106.03` `[80.65..106.72]` | `105.20` `[105.10..105.26]` (`-0.8%`) | **`143.44`** `[141.67..144.76]` | **faster (+35.3%)** |
| **`tg512` (tok/s)** | `106.47` `[82.68..106.70]` | `105.06` `[104.78..105.20]` (`-1.3%`) | **`142.81`** `[141.80..143.66]` | **faster (+34.1%)** |
| **Batch `B=4` (`n=128`, agg tok/s)** | n/a | **`145.18`** `[145.05..145.28]` (`36.29/user`) | **`234.96`** `[234.80..235.37]` (`58.74/user`) | **1.64x vs B=1** |
| **Batch `B=8` (`n=128`, agg tok/s)** | n/a | **`162.18`** `[161.82..162.19]` (`20.27/user`) | **`291.80`** `[291.69..292.44]` (`36.47/user`) | **2.03x vs B=1** |
| **Vision `448x448 -> 64 tok`** | n/a | **`55.83 ms`** `[55.78..55.97]` | same | **3.18x vs v1** |
| **Audio `user_audio.wav -> 60 tok`** | n/a | **`25.95 ms`** `[25.88..26.02]` | same | **3.79x vs v1** |
| **Load time / Peak phys (RSS)** | n/a | **`2.73 s`** / **`1.34 GB`** (`0.58 GB` RSS) | **`6.06 s`** / **`19.24 GB`** (`18.46 GB` RSS) | zero-copy vs repacked |

#### `nanoattention` 4-Prompt Coding Suite (`lru_cache`, `json_parser`, `sql_engine`, `diff_patch`, `max_tokens=512`, greedy, M3 Ultra)

Reference rows for `mlx_lm` and `nanoattention` (`nano_raw_m1`, non-speculative base AR) are taken from the Mac Studio `nanoattention-bench/decode_bench_results.json` baseline on the identical 40-layer 35B-A3B 4-bit backbone (`Qwen4-35B-A3B-4bit`, same M3 Ultra GPU, same 4 prompts, `ctx=4096`, `max_tokens=512`).

| Engine (M3 Ultra, 4 coding prompts, `max_tokens=512`) | Decode median (tok/s) | Prefill / TTFT | Load time | Peak phys / RSS |
|---|---:|---:|---:|---:|
| `mlx_lm` 4-bit (`decode_bench_results.json`, 35B-A3B) | `63.62` `[63.45..63.79]` | `463.0 tok/s` (`116.6 ms`) | `5.35 s` | `31.0 GB` / `28.05 GB` |
| `nanoattention` `nano_raw_m1` 4-bit (base AR, 35B-A3B) | `107.74` `[107.02..108.68]` | `890.9 tok/s` (`59.5 ms`) | `15.04 s` | `20.0 GB` / `0.19 GB` |
| `mlx-asm` MiniCPM-o 5.5 **NATIVE** (`Q4_K_M`, 20 runs: 4 prompts x 5) | `105.08` `[86.72..106.56]` | `494.7 tok/s` (`87.4 ms`) | `2.52 s` | `1.63 GB` / `0.57 GB` |
| `mlx-asm` MiniCPM-o 5.5 **Q4A** (`--q4a`, 20 runs: 4 prompts x 5) | **`141.81`** `[141.12..142.12]` | `536.3 tok/s` (`80.6 ms`) | `6.14 s` | `19.53 GB` / `15.96 GB` |

On the 4-prompt coding suite (`max_tokens=512`), `mlx-asm --q4a` is **2.23x faster** than `mlx_lm` (`141.81` vs `63.62 tok/s`) and **+31.6% faster** than `nanoattention` `nano_raw_m1` (`141.81` vs `107.74 tok/s`), with a `0.7%` min-max spread across all 20 runs. Note that `nanoattention` `nano_dflash2` (`227.69 tok/s` median) uses speculative drafting with a separate DFlash2 draft model, whereas all rows above are non-speculative base autoregressive decoding.

### Apple M5 MacBook Air (10-core GPU, 32 GB Unified RAM, macOS 26.6.2, Metal 4 SDK 27.3, AC Power 100%)

- **Memory and thermal note**: On the 32 GB M5 Air (~17.4 GB active+wired by macOS/desktop, `Device Utilization %=27` background UI), the full 21.15 GB 35B GGUF would exceed free RAM and measure SSD swap. We therefore benchmarked strictly in-RAM with zero swap using (a) the **real 1.00 GB Vision F16 and 602 MB Audio F16 towers** and (b) an **exact-width 4-layer (1/10th depth, 2.19 GB) MiniCPM-o 5.5 `Q4_K`/`Q6_K` GGUF** (`D=2048, HK=16, HV=32, SD=128, n_heads=16, n_kv=2, hd=256, E=256 top8, n_ff=512`), strictly interleaving 5 trials across every arm.

| Workload (M5 Air, 5 interleaved trials) | Metal 3 (`--metal4 off`) | Metal 4 (`--metal4 on`, `matmul2d`) | `llama-bench` (M5 Metal 4 Tensor) | Verdict |
|---|---:|---:|---:|---|
| **Real Vision `448x448 -> 64 tok` (1.0 GB F16)** | `235.52 ms` `[230.06..238.37]` | **`222.51 ms`** `[219.24..225.33]` | n/a | **faster (+5.8% M4 vs M3)** |
| **Real Audio `user_audio.wav -> 60 tok` (602 MB F16)** | `87.89 ms` `[86.38..89.72]` | **`79.79 ms`** `[78.53..80.89]` | n/a | **faster (+10.2% M4 vs M3)** |
| **4L LLM `tg128` NATIVE (`Q4_K`/`Q6_K`)** | `503.61` `[487.88..528.47]` tok/s | **`518.89`** `[438.45..542.25]` tok/s | `471.41` `[460.95..527.22]` tok/s | **faster (+10.1% vs `llama-bench`)** |
| **4L LLM `tg128` Q4A (`--q4a`)** | `590.21` `[515.54..616.68]` tok/s | **`589.26`** `[578.37..608.66]` tok/s | `471.41` `[460.95..527.22]` tok/s | **faster (+25.0% vs `llama-bench`)** |
| **4L LLM `pp512` Q4A (`--q4a`)** | `5815.6` `[5767.3..5859.7]` tok/s | **`8105.1`** `[7679.4..8332.2]` tok/s | `10507.7` `[9809.2..11051.6]` tok/s | **+39.4% M4 vs M3** (slower vs `llama.cpp` M5 `mul_mm_tensor`) |
| **4L LLM `pp512` NATIVE (`Q4_K`/`Q6_K`)** | `5547.5` `[5402.2..5764.1]` tok/s | `5585.6` `[5337.6..5699.8]` tok/s | `10507.7` `[9809.2..11051.6]` tok/s | no measurable diff M4 vs M3 (`M=16` kernel **2.80x faster**) |
| **4L LLM Batch `B=4` Q4A (`n=128`)** | `1033.7` `[813.6..1118.9]` agg | **`1065.0`** `[992.3..1137.0]` agg | n/a | **1.81x vs B=1** |
| **Kernel `Q4A M=16` (`N=8192 K=2048`)** | `0.578 ms` (`0.93 TFLOP/s`) | **`0.086 ms`** (**`6.28 TFLOP/s`**) | n/a | **faster (6.72x M4 vs M3)** |
| **Kernel `Q4A M=256` (`N=8192 K=2048`)** | `2.465 ms` (`3.48 TFLOP/s`) | **`1.484 ms`** (**`5.79 TFLOP/s`**) | n/a | **faster (1.66x M4 vs M3)** |

## License and Attribution Notes

- Upstream [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) model weights and reference modeling code are released under the **Apache License 2.0 (`Apache-2.0`)**.
- The GGUF container format (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) follows GGML specifications (`MIT`).

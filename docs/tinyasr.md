# TinyASR on Metal (`mlx-asm`)

Native C11, ARM64 NEON/SDOT, and Metal 3/4 inference engine for [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) `.tzf` / `.tzf.gz` models and Silero VAD ONNX models, integrated into `mlx-asm` with zero external runtime dependencies (only system `libz`, `Accelerate`, `Metal`, and `Foundation` on macOS).

## Architecture and Model Support

Both upstream TinyASR architectures are implemented end to end in both the Metal GPU engine and the portable C11 CPU reference engine:

- **Zipformer2 (`arch=0`, TZF1 through TZF6)**: 6-stack U-Net encoder (`dims=[192,256,384,512,384,256]`, `ds=[1,2,4,8,4,2]`, 15 layers, `pos_dim=48`), Conv2d + ConvNeXt 7x7 subsampling embedder, SwooshL/SwooshR activations, non-linear attention, dual self-attention + causal/chunkwise edge-scaled depthwise convolution, BiasNorm + learnable bypass, hybrid stateless-conv + LSTM decoder, TDT/RNN-T joiner, and End-of-Utterance (EOU) head.
- **Zapformer (`arch=1`, TZF7)**: 4-stack residual-scaled encoder (`dims=[256,384,512,384]`, `ds=[1,2,4,2]`, 23 layers), Swash embedder, RMSNorm, angular-frequency relative positional basis, causal weighted-mean attention + depthwise causal conv, CausalSeqNorm with ballast frames, 2-layer causal gated `dec_conv2`, and TDT joiner.
- **Silero VAD v5/v6**: built-in protobuf/ONNX parser plus batched STFT, 4-layer 1D Conv, and NEON-vectorized LSTM chunk scorer (`tasr_vad_run_batch`).

## Key Optimizations

1. **Single-command-buffer concurrent Metal 3 pipeline**: Fused GPU Kaldi Fbank (`tasr_fbank_f32_to_f16`, 0.032 ms for 20 s of audio / >620,000x realtime), Conv2d + ConvNeXt embedder, full multi-stack encoder, and FP16-to-FP32 `joiner.encoder_proj` all execute in a single `MTLCommandBuffer` using `MTLDispatchTypeConcurrent` with minimal explicit `MTLBarrierScopeBuffers` barriers and `MTLResidencySet`.
2. **Kernel fusions and native INT4 g=64 GEMMs**:
   - Adaptive `simdgroup_matrix` GEMMs (`64x64`, `32x32`, `16x32`) in both FP16 and native INT4 group-64 (`tasr_decode4` 0-ULP IEEE-754 `0x6400` nibble decode) with 9 function-constant epilogues (`FC_EPILOGUE` 0..8: plain, SwooshL, SwooshR, SiLU, Swash, ResidualAdd, ResidualBypassMid, ResidualAddCopy, ScaleAndCopyBypass).
   - Fused `tasr_zipf_nonlin_wv_gate` (fuses `v * tanh(s)` directly into the `simdgroup_matrix` tile loader, eliminating 15 dispatches per utterance).
   - Fused threadgroup-tiled `tasr_zipf_glu_conv_dw_swooshr` (computes GLU once into threadgroup SRAM and runs causal + chunkwise 31-tap depthwise conv + edge scaling + SwooshR, eliminating 30 dispatches and cutting global reads 31x).
   - Concurrent DAG scheduling runs independent branches (`copy || in_proj || linear_pos || ff1_in`, `attn_weights || ff1_out` in Zipformer2; `ff1_out || rmsnorm || rel_pos`, `qkp_in || vg_in`, `vg_gate_wm || attn_scores` in Zapformer) in parallel, cutting 113 serial barriers per Zipformer2 utterance and 115 per Zapformer utterance.
3. **Runtime-gated Metal 4 MPP path (`src/metal/tinyasr_metal4.metal`)**: Uses `mpp::tensor_ops::matmul2d(16, 32, 16)` on macOS 26+ Apple Neural Accelerator GPUs (`MTLGPUFamily 1010`), verified at init via `tasr_m4_layout_probe`, with automatic fallback to Metal 3 on macOS 15 and M1/M2/M3 Macs.
4. **ARM64 NEON/SDOT decoder with Copy-on-Write beam pool**:
   - Register-tiled `4x4`, `3x4`, `2x4`, and `1x4` ARM64 `vdotq_s32` INT8 GEMMs with `vpaddq_s32` vector epilogues (empirically 2.1x faster than `smmla` on M3 Ultra for `4x1056x512`: 13.50 us / 160 GOPS on one core, 195 GOPS on `4x2048x512`).
   - 32-byte `beam_hyp_t` with refcounted Copy-on-Write decoder state pool (`dec_pool_t`), flat token node arena (`tok_arena_t`), 256-slot O(1) `ih_cache_t`, NEON 4-wide fast `expf`/`sigmoid`/`tanh` for `log_sum_exp` and LSTM gates, and fused `tasr_decoder_greedy_eou` (reuses greedy LSTM state without replay).

## Build and Usage

```bash
make tinyasr
make test-tinyasr
```

CLI examples:

```bash
./build/tinyasr-cli model.tzf.gz audio.wav --lang en --beam 4
./build/tinyasr-cli model.tzf.gz audio.wav --lang en --mode fp16 --beam 4
./build/tinyasr-cli model.tzf.gz audio.wav --lang en --vad silero_vad.onnx --beam 4
./build/tinyasr-cli model.tzf.gz audio.wav --lang en --verify-cpu --profile --bench 7
./build/tinyasr-cli model.tzf.gz --bench-kernels
```

Portable non-Metal C11 build (no Metal or Objective-C required):

```bash
cc -O3 -std=c11 -Wall -Wextra -Wpedantic -DTASR_HAVE_ZLIB=1 -Isrc \
   src/tinyasr_cli.c src/tinyasr_core.c src/tinyasr_cpu.c -lm -lpthread -lz -o tinyasr-cli
```

## Splash Compatibility

We checked [`incoai/splash`](https://github.com/incoai/splash) explicitly: Splash is an LLM inference engine for Qwen models exposing OpenAI/Anthropic chat APIs and does **not** support TinyASR, Zipformer2, Zapformer, or speech-to-text models. Benchmarks therefore compare `mlx-asm` head-to-head against:

1. **Upstream `dkaraush/tinyasr`** (native ARM64 `aarch64-apple-darwin` release `libtinyasr.a` compiled with `rustc 1.100.1`, run at 1T, 4T, and 8T on the exact same host).
2. **Plain MLX 0.31.0 FP16** (exact Zipformer2 `en-ru-uk.tzf` encoder + `joiner.encoder_proj` running on the exact same M3 Ultra GPU, parity-verified at `cosine=0.999998` vs `mlx-asm`).

## Verified Benchmarks (Apple M3 Ultra)

- **Hardware**: Apple Mac Studio M3 Ultra (28 CPU cores: 20 P-cores, 60-core Metal 3 GPU, 96 GB unified RAM), macOS 15.6.
- **Measured host state**: load averages `2.28 / 2.57 / 2.79` before, `4.19 / 3.10 / 2.97` after; `vm.swapusage`: 49,241.50M used / 50,176.00M total (live Qwen4, EmbeddingGemma-2, and nemo-speech services remained idle and healthy throughout); disk 104 GiB free.
- **Protocol**: 3 warmups followed by 7 timed trials per single-utterance clip (5 trials for 50 s VAD+EOU file mode), reporting median and `[min..max]` range.
- **Limiter**: For single-utterance `beam=4`, the single-core INT8 beam decoder is ~62% of total time (`16.24 ms` vs `9.76 ms` GPU encoder on 10.44 s), running near the single-core L2 cache bandwidth roof (~80 GB/s). For the GPU encoder itself, latency scales as `~5.7 ms` fixed barrier overhead + `~0.33 ms/s` compute (>3,000x realtime marginal compute rate).

### Single-Utterance Zipformer2 (`en-ru-uk.tzf`, `en`)

| Clip | Audio | Upstream `tinyasr` 4T (`beam=4`) | Plain MLX FP16 (encoder only) | `mlx-asm` Q4 (`beam=4`) | `mlx-asm` FP16 (`beam=4`) | Speedup vs Upstream 4T (`beam=4`) | `mlx-asm` Q4 (`beam=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short_5s.wav` | 5.00 s | 59.39 ms `[58.79..59.46]` (84.2x) | 22.12 ms `[21.97..22.36]` (226.1x) | **16.22 ms** `[15.94..16.33]` (**308.4x**) | 16.44 ms `[16.29..16.65]` (304.1x) | **3.66x** (7.00x vs 1T) | **9.54 ms** `[9.43..9.63]` (**524.3x**) |
| `libri_10s.wav` | 10.44 s | 149.57 ms `[149.07..150.50]` (69.8x) | 27.77 ms `[27.47..28.07]` (375.8x) | **26.02 ms** `[25.82..26.39]` (**401.1x**) | 26.15 ms `[26.05..26.44]` (399.0x) | **5.75x** (12.55x vs 1T) | **13.32 ms** `[13.22..13.42]` (**783.5x**) |
| `mlk_13s.wav` | 13.00 s | 238.82 ms `[237.80..240.11]` (54.4x) | 29.91 ms `[29.24..30.22]` (434.6x) | **27.22 ms** `[27.18..27.43]` (**477.5x**) | 27.28 ms `[27.15..27.45]` (476.6x) | **8.77x** (19.30x vs 1T) | **12.36 ms** `[12.05..12.66]` (**1,051.9x**) |
| `concat_19s.wav` | 19.50 s | 418.12 ms `[415.59..422.97]` (46.6x) | 36.56 ms `[35.81..37.48]` (533.3x) | **37.63 ms** `[36.96..38.46]` (**518.1x**) | 37.90 ms `[37.46..38.57]` (514.5x) | **11.11x** (26.17x vs 1T) | **16.47 ms** `[16.36..16.59]` (**1,184.0x**) |

Note on encoder-only comparison vs Plain MLX 0.31.0 FP16 (same GPU, same weights):
- `mlx-asm` GPU encoder (`fbank + embed + encoder + joiner.enc`): **7.78 ms** (5 s), **9.76 ms** (10.44 s), **10.42 ms** (13 s), **12.41 ms** (19.5 s) -> **2.84x to 2.95x faster** than Plain MLX FP16 (`22.12 ms` to `36.56 ms`). Full end-to-end `mlx-asm` (`beam=4` including decoder) is still faster than MLX's encoder alone on 5 s, 10.44 s, and 13 s clips.

### Long-Form Full VAD + EOU File Pipeline & Zapformer

| Workload | Audio | Upstream `tinyasr` 4T | `mlx-asm` Q4 | `mlx-asm` FP16 | Speedup vs Upstream 4T |
|---|---:|---:|---:|---:|---:|
| `long_50s.wav` (VAD+EOU, `beam=4`) | 49.87 s | 1,122.21 ms `[1,117.46..1,126.15]` (44.4x) | **353.65 ms** `[352.42..354.84]` (**141.0x**) | 355.10 ms `[352.37..355.82]` (140.4x) | **3.17x** |
| `long_50s.wav` (VAD+EOU, `beam=1`) | 49.87 s | 965.39 ms `[964.13..975.65]` (51.7x) | **282.39 ms** `[281.89..283.38]` (**176.6x**) | n/a | **3.42x** |
| Zapformer `ja.tzf` (`libri_10s`, `beam=4`) | 10.44 s | 171.43 ms `[170.73..174.46]` (60.9x) | **38.06 ms** `[37.83..38.58]` (**274.2x**) | 38.20 ms `[37.86..38.71]` (273.1x) | **4.50x** |
| Zapformer `ja.tzf` (`libri_10s`, `beam=1`) | 10.44 s | n/a | **16.62 ms** `[16.52..16.66]` (**627.8x**) | n/a | n/a |

### Load Time, Memory Footprint, and Numerical Parity

| Engine (`en-ru-uk.tzf`) | Load Time | Weight Memory | Peak RSS (10.44 s / 50 s) | Encoder Cosine vs FP32 CPU | Transcript WER / CER vs Upstream (`beam=4`) |
|---|---:|---:|---:|---:|---:|
| Upstream `tinyasr` 4T | 74.7 ms | ~38 MB | 306.9 MB / 485.2 MB | 1.000000 (ref) | 0.00% / 0.00% (ref) |
| Plain MLX 0.31.0 FP16 | 116.7 ms | ~115 MB | n/a (encoder only) | 0.999998 (vs Metal) | n/a |
| **`mlx-asm` Metal Q4 (default)** | **46 to 54 ms** | **33.7 MB** | **135.4 MB / 231.7 MB** | **1.000000** (`max_abs=0.00102`) | **0.00% / 0.00%** (exact word match on all 5 clips) |
| **`mlx-asm` Metal FP16** | **187 to 189 ms** | **111.4 MB** | **300.2 MB / 348.4 MB** | **1.000000** (`max_abs=0.00102`) | **0.00% / 0.00%** (exact word match on all 5 clips) |

Zapformer `ja.tzf` Metal vs FP32 CPU parity: `cosine=0.999998`, `max_abs=0.00037` (FP16) and `max_abs=0.00039` (Q4).

## License and Attribution Notes

- Upstream [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (reference Rust code and all `.tzf.gz` model files) is licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.
- Training data for upstream models is **YODAS v3** (`CC BY 3.0`).
- **Silero VAD** (`silero_vad.onnx`) is licensed under the **MIT License**.
- The `mlx-asm` TinyASR engine in `src/tinyasr*.{h,c}` and `src/metal/tinyasr*.{m,metal}` is a clean-room C11/Objective-C/Metal implementation that reads upstream `.tzf` model weights at runtime; no `.tzf` or `.onnx` weights are committed to this repository. Any distribution bundling upstream `.tzf` weights must comply with `GPL-3.0-or-later`.

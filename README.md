<div align="center">

<img src="docs/assets/logo.png" alt="mlx-asm logo: a brushed-metal bone engraved with mlx" width="300"/>

# mlx-asm

**Zero-dependency LLM inference in pure C11, hand-written assembly, and Metal 3.**

No MLX. No PyTorch. No CUDA toolkit. No third-party runtime libraries.<br/>
Zero-copy `mmap` straight from GGUF into hand-tuned x86-64, ARM64, and Apple Silicon GPU kernels.

[![C11 + Assembly + Metal 3](https://img.shields.io/badge/C11_%2B_Assembly_%2B_Metal_3-zero_deps-d8dbe0?style=flat-square&labelColor=17181a)](Makefile)
[![Linux binary](https://img.shields.io/badge/Linux_x86--64_binary-89_KB-d8dbe0?style=flat-square&labelColor=17181a)](BENCHMARK_LOG.md)
[![ISA](https://img.shields.io/badge/ISA-AVX2_%7C_AVX--512_%7C_NEON_%7C_SDOT_%7C_I8MM_%7C_Metal_3-d8dbe0?style=flat-square&labelColor=17181a)](#hardware-and-isa-support)
[![GGUF](https://img.shields.io/badge/GGUF_v2%2Fv3-Q8__0_%7C_Q4__0_%7C_F16_%7C_BF16_%7C_F32-d8dbe0?style=flat-square&labelColor=17181a)](#supported-models)

<img src="docs/assets/headline-v2.svg" alt="Headline numbers: 492.0 tok/s NemoChonk-Nano-95B-A7B at B=8, 448.6 tok/s Qwen4-35B-A3B peak JSON (130.0 vs 89.4 tok/s llama.cpp base decode), 341.4 tok/s Qwen3-0.6B Metal 3 decode, 89 KB Linux binary" width="100%"/>

[Headline numbers](#headline-numbers) · [Quickstart](#quickstart) · [Benchmarks](#verified-benchmarks) · [Architecture](#architecture) · [Hardware](#hardware-and-isa-support) · [Layout](#repository-layout)

</div>

## Headline numbers

All figures are measured, greedy (`temp=0`), and reproduced from [BENCHMARK_LOG.md](BENCHMARK_LOG.md) and the harnesses in [`bench/`](bench).

| Model | Hardware | Result | Detail |
|---|---|---:|---|
| **Qwen4-35B-A3B + DFlash2** | M3 Ultra, 60-core Metal 3 | **130.0 tok/s** base `T=1`, **448.6 tok/s** peak JSON | vs **89.4 tok/s** `llama.cpp` Q4_K_M (`1.45x` base); **18.6 GB** vs **36.0 GB** RAM |
| **NemoChonk-Nano-95B-A7B** | M3 Ultra, 60-core Metal 3 | **114.9 tok/s** `B=1`, **477.5 tok/s** `B=8` (pure AR) | **183.2 tok/s** `B=1` and **492.0 tok/s** `B=8` with MTP3 + SAM (1.48x to 1.97x FireLang v0.3.90 AR) |
| **Qwen3-0.6B** `Q8_0` | M3 Ultra, 60-core Metal 3 | **341.4 tok/s** decode | 1,060.7 tok/s prefill |
| **Qwen3-0.6B** `Q8_0` | M3 Ultra, one ARM64 core | **185.1 tok/s** prefill | I8MM `smmla`, +99.2% over the `sdot` baseline |
| **Glimmer 1.5 (Meta INT4 g256 + DFlash2)** | M3 Ultra (Metal 3.2) & M5 Air (Metal 4) | **251.8 tok/s** `8u` M3U, **73.8 / 54.2 tok/s** M5 cold/warm | `43.5-44.8 tok/s` `1u AR` M3U (`80%` BW), `225.7 / 168.9 tok/s` M5 Metal 4 prefill (`+57.6%` warm decode vs Metal 3.2 `candC`) |
| **The engine itself** | Linux x86-64 | **89 KB** binary | 582 KB on macOS with Metal 3/4, HTTP/SSE server, and Studio UI |

## What it is

`mlx-asm` is a minimal, inspectable inference engine built to answer one systems question: **how fast can a zero-dependency C11, hand-written assembly, and raw Metal 3 engine run real quantized transformers across heterogeneous CPUs and Apple Silicon GPUs?**

| | |
|---|---|
| **Runtime ISA dispatch** | `CPUID`/`XGETBV` on x86-64 (AVX-512 VNNI → AVX2+FMA+F16C → portable C) and `sysctlbyname`/`getauxval` on ARM64 (I8MM `smmla` → DotProd `sdot`+FP16 → ARMv8.0 NEON → portable C). A `PORTABLE=1` build has zero assembly and runs on any POSIX architecture. |
| **Hand-written quantized linear algebra** | Native GGUF `Q8_0`, `Q4_0`, `F16`, `BF16`, and `F32` weights, including 4-token batched prefill (`matmul_q8_0_b4`) in AVX2, AVX-512 VNNI, ARM64 DotProd, and ARM64 I8MM `smmla`. |
| **Fused Metal 3 shaders** | Dense GGUF models (Qwen3-0.6B) and hybrid MoE with speculative decoding (Qwen4-35B-A3B + DFlash2, NemoChonk-Nano-95B-A7B with MTP3 + SAM). |
| **Zero-copy everything** | Weights stay in page-aligned `mmap` memory for CPU kernels and for Metal via `newBufferWithBytesNoCopy`. |
| **Batteries included** | OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` over HTTP/SSE, a BPE tokenizer, and an embedded Studio UI, all inside the same binary. |

## Quickstart

### Build and verify

```bash
make all              # build/mlx-asm + kernel tests + microbenchmarks
make test             # every CPU asm and Metal kernel vs a double-precision C reference
make bench-0.8b       # 28-layer 0.8B linear throughput benchmark
```

### Run a dense GGUF model

```bash
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend asm --threads 8
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend metal
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -n 48 --threads 8 --compare
```

### Run Qwen4-35B-A3B + DFlash2 (macOS, Metal 3)

```bash
# 4-bit Group-64 affine Q4A (320+ tok/s coding, 438+ tok/s JSON)
MLXASM_TARGET_Q4=1 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  -p "Write a thread-safe LRU cache in Python" -n 755
```

### Serve OpenAI and Anthropic APIs with the embedded Studio

```bash
MLXASM_PF_CHUNK=2048 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  --serve --host 0.0.0.0 --port 8080 --ctx 500000
```

### Portable build and ISA overrides

```bash
make clean && make PORTABLE=1 all && make test    # pure C11: RISC-V, PPC64, legacy x86-64, audits

MLXASM_ISA=scalar ./build/test_kernels            # portable C fallback
MLXASM_ISA=avx2   ./build/bench_0_8b              # x86-64 AVX2 + FMA + F16C
MLXASM_ISA=i8mm   ./build/bench_0_8b              # ARM64 I8MM smmla + DotProd
```

## Verified benchmarks

<p align="center">
  <img src="docs/assets/benchmarks-v3.svg" alt="Qwen4-35B-A3B versus llama.cpp, NemoChonk-Nano-95B-A7B batch decode scaling, and kernel hillclimb gains on Linux x86-64 and Apple M3 Ultra" width="100%"/>
</p>

Test hardware: **Apple Mac Studio M3 Ultra** (28-core ARM64 with I8MM, 60-core Metal 3 GPU, 96 GB unified memory) and **Intel Core i5-10210U** (4c/8t, AVX2/FMA/F16C, Linux). Full iteration logs, variance ranges, and reverted experiments live in [BENCHMARK_LOG.md](BENCHMARK_LOG.md).

### NemoChonk-Nano-95B-A7B (B=1..8 batch matrix)

Branch `perf/nemochonk-5x-firelang`, Apple M3 Ultra 60-core GPU, 96 GB. Head to head on the 6-case `B=1..8` held-out matrix in [`bench/bench_heldout_6.py`](bench/bench_heldout_6.py): greedy `temp=0`, strict `(gen - B) / decode_s` alignment.

| Case | FireLang v0.3.90 (AR) | `mlx-asm` pure AR (`--draft-n 0`, `NGRAM=0`) | `mlx-asm` MTP3 + SAM | Speedup vs FireLang (AR) |
|---|---:|---:|---:|---:|
| `b1_math_proof` (B=1) | 59.2 tok/s | **114.9 tok/s** | **183.2 tok/s** | **1.94x** (3.09x MTP3) |
| `b2_json_sql` (B=2) | 105.0 tok/s | **171.3 tok/s** | **172.9 tok/s** | **1.63x** |
| `b3_extreme_ragged` (B=3) | 143.8 tok/s | **212.1 tok/s** | **212.6 tok/s** | **1.48x** |
| `b6_multidomain` (B=6) | 206.3 tok/s | **389.8 tok/s** | **384.8 tok/s** | **1.89x** |
| `b8_max_batch` (B=8) | 242.7 tok/s | **477.5 tok/s** | **492.0 tok/s** | **1.97x** (2.03x MTP3) |
| `b3_real_long_1k` (B=3) | 142.5 tok/s | **215.5 tok/s** | **216.1 tok/s** | **1.51x** |

<p align="center">
  <img src="docs/assets/nemochonk_speed_comparison.png" alt="NemoChonk-95B speed comparison" width="49%"/>
  <img src="docs/assets/nemochonk_ram_scaling.png" alt="NemoChonk-95B RAM scaling" width="49%"/>
</p>

<p align="center"><sub>Left: decode throughput across context lengths. Right: peak OS RAM as batch and context grow.</sub></p>

### Qwen4-35B-A3B + DFlash2

`--draft-n 7`, `temp=0`, Apple M3 Ultra 60-core GPU.

| Workload | `mlx-asm` Q4A (`MLXASM_TARGET_Q4=1`) | `mlx-asm` Q8_0 (default) | `llama.cpp` Q4_K_M (ref)* |
|---|---:|---:|---:|
| **Live Python LRU coding** (755 tok) | **320.2 tok/s wall** (`331.7` GPU) | **230.0 tok/s wall** (`236.2` GPU) | n/a |
| **Peak structured JSON** (512 tok) | **438.0 tok/s** (`448.6` with `HC_Q8P`, `465.0` GPU) | **332.0 tok/s** | n/a |
| **Base `T=1`** (plain decode, no draft) | **123.7 tok/s** (`130.0` with `HC_Q8P`) | **104.9 tok/s** | 89.4 tok/s (`tg128`) |
| **Tiled prefill** | **1,457.0 tok/s** warm | **1,811.8 tok/s** | 1,804.9 tok/s (`pp2048`) |
| **Cold load** (zero-copy mmap) | **0.54 s** (cached) | **0.19 s** | n/a |
| **GPU RAM** | **18.6 GB** | **37.5 GB** (500K ctx) | 36.0 GB |

<sub>*`llama.cpp` reference measured on the same `hcserver` M3 Ultra with patched Metal kernels (`Q4_K_M`, `-ub 2048`).</sub>

### Qwen3-0.6B, end to end

`Qwen3-0.6B-Q8_0.gguf` (633.2 MB zero-copy, 28 layers, 48 generated tokens, greedy) on the M3 Ultra.

| Backend / ISA | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Gain |
|---|---:|---:|---:|---:|
| C11 `-O3 -mcpu=native` (1T) | 81.7 | 72.8 | 13.73 | 1.00× (compiler ref) |
| ARM64 asm 1T, baseline (`sdot`) | 92.9 | 82.0 | 12.20 | baseline |
| **ARM64 asm 1T, new (`i8mm` + `zip1` SDOT)** | **185.1** | **83.8** | **11.94** | **+99.2% PF / +2.2% Dec** |
| ARM64 asm 8T, baseline (`sdot`) | 394.5 | 241.2 | 4.15 | baseline |
| **ARM64 asm 8T, new (`i8mm` + `zip1` SDOT)** | **599.0** | **251.3** | **3.98** | **+51.8% PF / +4.2% Dec** |
| Metal 3 GPU, baseline (`4r/sg`) | 1,054.2 | 291.6 | 3.43 | baseline |
| **Metal 3 GPU, new (`1r add` + `2r QKV`)** | **1,060.7** | **341.4** | **2.93** | **+17.1% Dec (344.4 GPU)** |

### Linear-layer kernels

`bench_0_8b`: 28 layers plus a 151,936-vocab LM head.

| Hardware | Kernel / quant | Baseline (1T / MT) | Optimized (1T / MT) | Gain |
|---|---|---:|---:|---:|
| **Linux x86-64** (i5-10210U 4c/8t AVX2) | `Q8_0` MatVec (decode) | 14.2 / 36.7 tok/s | **21.4 / 61.4 tok/s** | **+50.7% / +67.3%** |
| **Linux x86-64** (i5-10210U 4c/8t AVX2) | `Q8_0` 4-token prefill (`3072×1024`) | 3,123 / 11,647 l-t/s | **6,367 / 13,979 l-t/s** | **2.04× / +20.0%** |
| **Linux x86-64** (i5-10210U AVX2) | `ai_quantize_q8_0` (`n=3072`) | 12.37 µs | **1.08 µs** | **11.46×** |
| **Linux x86-64** (i5-10210U AVX2) | `Q4_0` MatVec (new native asm) | n/a | **25.2 / 62.5 tok/s** | new |
| **Apple M3 Ultra** (ARM64 16T) | `Q8_0` MatVec (decode) | 108.3 / 602.2 (8T) | **108.5 / 670.0 (16T)** | **534.5 GB/s FFN** |
| **Apple M3 Ultra** (ARM64 16T) | `Q4_0` MatVec (new native asm) | n/a | **105.5 / 799.0 (16T)** | **283.5 GB/s LM** |

## Architecture

<p align="center">
  <img src="docs/assets/architecture-v2.svg" alt="mlx-asm execution architecture: zero-copy GGUF loader and C11 frontend, runtime ISA dispatch with a 64-thread pool, and five kernel tiers" width="100%"/>
</p>

### Key systems techniques

| Technique | Where | What it does |
|---|---|---|
| **x86-64 AVX2 Port-5 unblocking** | `src/x86_64/matvec_q8_0.S`, `matmul_q8_0.S`, `matvec_q4_0.S` | Replaces Skylake Port-5-bound `vpmovsxbw` + `vphaddd` loops with `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd` (zero saturation for arbitrary `int8` weights with `[-127, 127]` activations), 4-row `vpunpck*` horizontal reduction, GP-packed 4-wide `vcvtph2ps`, and unbiased nibble `sum(nib * x) - 8 * sum(x)` for `Q4_0`. |
| **ARM64 I8MM `smmla` 2×4 prefill and prefetcher-safe linear SDOT** | `src/aarch64/i8mm_q8_0.S`, `matvec_q8_0.S` | Uses ARMv8.6-A `smmla` (2×8 × 8×2 → 2×2 `int32` matrix multiply with zero horizontal reductions) to nearly double single-core prefill (`92.9 → 185.1 tok/s`), paired with a single-stream 4-block `zip1`-tree SDOT matvec designed for Apple Silicon's sequential L1/L2 prefetcher. |
| **Metal 3 occupancy and single-sync speculation** | `src/metal/` | High-occupancy `1-row/simdgroup` residual-add (`Wo`/`Wdown`) and `2-row/simdgroup` fused RMSNorm+QKV decode kernels saturate 60-core M3 Ultra GPUs (`+17.1%` end-to-end Qwen3-0.6B decode), while Qwen4-35B-A3B fuses target verify, single-sync GPU greedy accept, and DFlash2 draft proposal. |
| **Zero-copy GGUF `mmap` and 64-thread spin-barrier pool** | `src/gguf.c`, `src/ref/mt_dispatch.c` | Weights stay in page-aligned `mmap` memory (zero weight copies for CPU or Metal `newBufferWithBytesNoCopy`), dispatched across a persistent lock-free spin-barrier thread pool supporting up to 64 threads. |

## Hardware and ISA support

| Architecture / backend | ISA tier | Runtime detection | Quantized kernels | Verification status |
|---|---|---|---|---|
| **Apple Silicon GPU** | Metal 3 (`MSL`) | macOS compile + runtime device | `Q8_0`, `Q4A` (Qwen4), `Q8P`, `F32` | Verified on M3 Ultra (`341.4 tok/s` 0.6B, `448.6` Qwen4) |
| **ARM64 (macOS / Linux)** | `aarch64-i8mm-dotprod-fp16` | `sysctlbyname` / `getauxval(AT_HWCAP2)` | `Q8_0` (`smmla` + `sdot`), `Q4_0`, `F32` | Verified on M3 Ultra (`ALL PASSED`) |
| **ARM64 (macOS / Linux)** | `aarch64-dotprod-fp16` | `sysctlbyname` / `getauxval(AT_HWCAP)` | `Q8_0` (`sdot`), `Q4_0`, `F32` | Verified via `MLXASM_ISA=dotprod` |
| **ARM64 (ARMv8.0+)** | `aarch64-neon` | Default ARM64 baseline | `F32` NEON + C quantized fallback | Verified via `MLXASM_ISA=neon` |
| **x86-64 (AVX-512)** | `x86_64-avx512-vnni` | `CPUID` + `XGETBV` (ZMM state) | `Q8_0` (`vpdpbusd` + b4), `Q4_0`, `F32` | Statically assembled; runtime untested on AVX-512 hardware |
| **x86-64 (Haswell+)** | `x86_64-avx2-fma` | `CPUID` + `XGETBV` (YMM state) | `Q8_0` (`vpmaddubsw` + b4), `Q4_0`, `F32` | Verified on Intel i5-10210U (`ALL PASSED`) |
| **Any POSIX CPU** | `portable-c` (`PORTABLE=1`) | Auto on unknown arch or `MLXASM_ISA=scalar` | `Q8_0`, `Q4_0`, `F16`, `BF16`, `F32` | Verified on Linux x86-64 and macOS ARM64 (`ALL PASSED`) |

## Supported models

| Family | Source | Details |
|---|---|---|
| **Dense transformers** | `src/model.c` | Zero-copy GGUF v2/v3 for **Qwen3 / Qwen2 / Llama-style** architectures across `Q8_0`, `Q4_0`, `F16`, `BF16`, and `F32` weights, with automatic tied/untied embeddings and optional QK-RMSNorm. |
| **Glimmer 1.5 + DFlash2** | `src/metal/glimmer*` | 52-layer hybrid sliding/global GQA 16:1 model in Meta INT4 `g256` with **DFlash2** speculative decoding, full **Metal 4 (`matmul2d`)** prefill/FA2/`M=16` NoSAL decode on M5, and **Metal 3.2** zero-SAL `M=1`/`M=8`/`M=16` kernels on M3 Ultra. |
| **Hybrid MoE + speculative** | `src/metal/qwen4_*` | **Qwen4-35B-A3B**: 40-layer Gated DeltaNet, 256-expert top-8 MoE, 4-stream Hyper-Connections, 500K native QSA sparse attention, and **DFlash2** speculative decoding. |
| **Omni-modal Hybrid MoE** | `src/minicpmo_*`, `src/metal/minicpmo*` | **MiniCPM-o 5.5 (35B-A3B)**: 40-layer hybrid GatedDeltaNet + Full GQA MoE (`249.3 tok/s` `tg128` / `234.1 tok/s` `n=512` `nano` Q4A pure AR = `57.4%` empirical STREAM, `133.5-139.6 tok/s` zero-copy NATIVE, `2,199 tok/s` `pp512`, `2,076 tok/s` `pp2048`, `586.5 agg tok/s` at `B=8`, lossless `--sam` on M3 Ultra), 27-layer SigLIP2 Vision + `vit_merger` + resampler, and 24-layer Whisper Audio + projector, with Metal 3 and runtime-gated Metal 4 zero-spill `32x32x32` INT8 / FP16 `matmul2d` + FlashAttention (`19,716 tok/s` Q4A `pp512` / `18.33 TFLOP/s` dense kernel, `18,834 tok/s` `pp2048`, `839.2 tok/s` `tg128` / `1,006 tok/s` GPU roofline = `98.1%` spec BW, `4,167 agg tok/s` at `B=8`, `139.0 ms` Vision, `45.6 ms` Audio on M5 Air; full hardware roofline audit in [docs/minicpmo55.md](docs/minicpmo55.md)). |

## Runtime flags

| Variable | Effect |
|---|---|
| `MLXASM_ISA` | Force CPU dispatch tier: `auto`, `scalar`, `avx2`, `avx512`, `neon`, `dotprod`, `i8mm` |
| `AI_THREADS` | Thread count for `bench_0_8b` (up to 64 threads) |
| `MLXASM_TARGET_Q4=1` | Group-64 affine 4-bit Q4A weights on Metal (18.6 GB GPU RAM; cached in `/tmp`) |
| `MLXASM_METAL4` | Metal 4 `matmul2d` kernels: on by default with macOS 26 and an M5 GPU, `0` disables, `1` forces |
| `MLXASM_HC_Q8P` | Q8 Hyper-Connections (`448.6 tok/s` JSON, `130.0 tok/s` Base `T=1`): on by default with Metal 4, off otherwise. Rounds the BF16 weights to 8 bits; `0` keeps them exact |
| `MLXASM_PF_INT8=1` | INT8 activation prefill on Metal 4 for chunks of `MLXASM_PF_INT8_MIN` (192) rows or more. Rounds activations, so it is opt-in |
| `MLXASM_PREFIX_SPLIT=0` | Stop checkpointing at the last chat turn a prompt shares with earlier requests |
| `MLXASM_NO_SAM=1` | Disable suffix automaton drafting (DFlash2 only) |
| `MLXASM_PROFILE=2` | Per-stage Metal GPU timestamp profiler |
| `MLXASM_ROOFLINE=1` | Per-phase Glimmer 1.5 GPU roofline audit (ms, GB/s, TFLOP/s, bubble, host overhead) |
| `MLXASM_MG_M4_DEC8=1` | Opt-in Metal 4 `M=2..8` decode on M5 (default off; Metal 3.2 `candC` stays faster on fanless Air) |
| `MLXASM_KV_Q4=1` | Opt-in Meta Q4_1 group-32 KV cache on Glimmer 1.5's 13 global attention layers |
| `MLXASM_TEMP=0.0` | Deterministic greedy decoding |

## Repository layout

```text
src/
├── kernels.h            Shared C11 ABI and ISA capability flags across all backends
├── cpu_dispatch.c       Runtime CPUID/XGETBV and sysctl/auxv multi-tier dispatcher
├── asm_macros.h         Cross-OS ELF (Linux) / Mach-O (macOS) assembly macros
├── x86_64/*.S           AVX2+FMA+F16C (Q8_0, Q4_0, b4 prefill, quantize) + AVX-512 VNNI
├── aarch64/*.S          ARM64 NEON, 4-block zip1-tree SDOT, I8MM smmla prefill, Q4_0
├── metal/               Metal 3 compute shaders and Obj-C hosts (Qwen3 dense + Qwen4/DFlash2)
├── ref/                 Double-precision reference, portable C11 fallbacks, 64T thread pool
├── gguf.c / model.c     Zero-copy GGUF v2/v3 mmap loader and multi-quant transformer runtime
├── tokenizer.c          Zero-dependency BPE tokenizer
└── server.c / web_ui.h  OpenAI/Anthropic HTTP+SSE server and embedded dark Studio UI
tests/                   Double-precision accuracy oracle for all CPU ISA tiers and Metal
bench/                   Side-by-side GB/s and 0.8B 28-layer throughput harnesses
docs/                    Architecture design, SVG diagrams, and protocol notes
BENCHMARK_LOG.md         Full hillclimb decision log, methodology, and variance ranges
```

## Further reading

| Document | Contents |
|---|---|
| [BENCHMARK_LOG.md](BENCHMARK_LOG.md) | Every hillclimb iteration, kept or reverted, with methodology and variance ranges |
| [docs/design.md](docs/design.md) | Architecture notes |
| [docs/protocol.md](docs/protocol.md) | Protocol notes |
| [docs/tinyasr.md](docs/tinyasr.md) | Native Metal 3/4 TinyASR engine, architecture, license notes, and benchmarks |
| [docs/minicpmo55.md](docs/minicpmo55.md) | Native Metal 3/4 MiniCPM-o 5.5 omni-modal engine, architecture, parity, license notes, and benchmarks |

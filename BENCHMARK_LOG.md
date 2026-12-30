# Benchmark & Hillclimb Log

Disciplined recursive self-improvement log on branch `rsi/perf-and-hardware` (base commit `9b9e15d` on `master`). Every kept iteration was gated on 100% passing correctness tests against double-precision C reference (`make test`) and repeatable multi-run measurements.

## Test Hardware

| Host | CPU / ISA | GPU | RAM | OS / Compiler |
|---|---|---|---|---|
| `lintlabs-1` | Intel Core i5-10210U (4c/8t, AVX2/FMA/F16C, 6 MB L3) | n/a | 31 GiB | Debian Linux 6.1, `gcc` |
| `hcserver` | Apple M3 Ultra (28c ARM64: NEON + DotProd + FP16 + BF16 + I8MM) | Apple M3 Ultra 60-core Metal 3 | 96 GB Unified | macOS 15.6 (Darwin 24.6), `clang` |

## Iteration Summary

| Iter | Commit | Target | Hypothesis / Mechanism | Before | After | Delta | Verdict |
|---:|---|---|---|---|---|---|---|
| 0 | `9b9e15d` | Baseline | Unmodified `master` (`build/mlx-asm`: 78,856 B Linux / 562,136 B macOS) | x86 Q8 14.2/36.7 t/s; M3U 0.6B: 92.9/394.5 PF, 82.0/241.2 CPU dec, 291.6 Metal dec | n/a | n/a | baseline |
| 1 | `fe52ee4` | x86-64 `Q8_0` decode | Replace Port-5-bound `vpmovsxbw`+`vphaddd` with `vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd`, 4-row `vpunpck*` reduce, GP-packed 4-wide `vcvtph2ps` | 14.2 / 36.7 tok/s (1T/4T) | **20.7 / 58.2 tok/s** (med of 5, range 56.9–60.6) | **+45.8% / +58.6%** | **KEPT** |
| 2 | n/a | x86-64 `Q8_0` decode | 2-block unroll (68 B/iter) + 8-wide `vcvtph2ps` | 20.7 / 58.2 tok/s | 18.9 / 58.8 tok/s | -8.7% 1T / noise 4T | **REVERTED** (overflowed Skylake 64-uop LSD) |
| 3 | `1bafe20` | x86-64 `Q8_0` prefill | Add native AVX2+F16C `ai_matmul_q8_0_b4` (reads `W` and computes `vpabsb(W)` once across 4 tokens) | 3,123 / 11,647 layer-tok/s (1T/4T, `3072×1024`) | **6,367 / 13,979 layer-tok/s** (med of 5) | **+103.9% (2.04×) / +20.0%** | **KEPT** |
| 4 | `d55709e` | Runtime ISA + AVX-512 + Portable | Add `CPUID`/`XGETBV` & `sysctl`/`getauxval` dispatcher, AVX-512 VNNI `vpdpbusd` kernel, AVX2 `ai_quantize_q8_0`, and `PORTABLE=1` C11 fallback | quantize 12.37 µs (`n=3072`); Q8 4T 58.2 tok/s | **quantize 1.08 µs (11.46×)**; Q8 1T/4T **21.4 / 61.4 tok/s** | **11.46× quant / +5.5% Q8 4T** | **KEPT** |
| 5a | n/a | ARM64 `Q8_0` decode | 4-row strided SDOT tiling on Apple M3 Ultra | 58.8 GB/s 1T (108.3 tok/s) | 36.6 GB/s 1T (67.6 tok/s) | -37.6% | **REVERTED** (multi-stream stride aliasing defeated M3 prefetcher) |
| 5b | n/a | ARM64 `Q8_0` decode | 1-row 4-block linear SDOT using serial `mov v16.h[i]` lane inserts | 58.8 GB/s 1T | 36.7 GB/s 1T | -37.6% | **REVERTED** (4-deep serial partial-register write chain) |
| 5 | `edae30e` | ARM64 I8MM + SDOT + 64T | Add I8MM `smmla` 2×4 prefill (`i8mm_q8_0.S`), 1-row 4-block `zip1`-tree SDOT matvec, NEON `ai_quantize_q8_0`, 64-thread pool | M3U Qwen3-0.6B: 92.9/394.5 PF, 82.0/241.2 dec (1T/8T); `bench_0_8b` 602.2 (8T) | **185.1 / 599.0 PF**, **83.8 / 251.3 dec** (1T/8T); `bench_0_8b` **606.7 (8T) / 670.0 (16T)** | **+99.2% 1T PF / +51.8% 8T PF / +4.2% 8T dec** | **KEPT** |
| 6 | `4be425a` | Metal 3 GPU decode | Switch `matvec_q8_0_f32_add` to `1r/sg` (256→1024 sg) & `matvec_qkv_rms` to `2r/sg` (512→1024 sg) to lift 60-core M3 Ultra occupancy | M3U Qwen3-0.6B Metal decode: 291.6 tok/s (3.43 ms/tok) | **341.4 tok/s** (med of 5, range 339.9–342.1; 2.93 ms/tok, 344.4 GPU) | **+17.1%** (-27 net lines) | **KEPT** |
| 7 | `2a1bb1c` | Multi-quant GGUF (`Q4_0`/`F16`/`BF16`) | Native AVX2 (`nibble*x - 8*sum_x`) & ARM64 SDOT `ai_matvec_q4_0` + multi-quant `model.c` loader | `Q8_0` only | **Q4_0**: x86 **25.2 / 62.5 tok/s** (1T/4T); M3U **105.5 / 799.0 tok/s** (1T/16T) | New quant (+19% vs Q8 16T) | **KEPT** |

## Binary Size Evolution

| Milestone | Linux x86-64 (`build/mlx-asm`) | macOS ARM64+Metal (`build/mlx-asm`) |
|---|---:|---:|
| Baseline (`9b9e15d`) | 78,856 B (`text=58,661`) | 562,136 B (`__TEXT=475,136`) |
| Final (`rsi/perf-and-hardware`) | **89,120 B** (`text=67,926`) | **581,768 B** |

Delta: **+10.3 KB** on Linux for full runtime CPUID dispatch, AVX-512 VNNI kernels, 4-token prefill assembly, AVX2 quantizer, native `Q4_0` assembly, and `F16`/`BF16`/`Q4_0`/`F32` GGUF support.

## Hardware & Verification Matrix

- **Verified empirically (100% pass, 0 failures)**:
  - Linux x86-64 AVX2+FMA+F16C (`make test`, `bench_0_8b`, `bench_b4`, `bench_q`, `bench_q4`)
  - Linux x86-64 runtime fallback (`MLXASM_ISA=scalar ./build/test_kernels`)
  - Linux pure portable C11 build (`make PORTABLE=1 all && make test`)
  - macOS Apple M3 Ultra ARM64 I8MM (`aarch64-i8mm-dotprod-fp16`), DotProd (`MLXASM_ISA=dotprod`), ARMv8.0 NEON (`MLXASM_ISA=neon`), Portable (`MLXASM_ISA=scalar`), and Metal 3 (`make test`, `bench_0_8b`, `Qwen3-0.6B-Q8_0.gguf --compare`, `Qwen4-35B-A3B` Q8_0 + DFlash2 live runs: 221.1 tok/s wall / 268.7 tok/s GPU on JSON, 260.4 tok/s wall / 274.9 tok/s GPU on Tokyo SVG).
- **Statically verified only (untested on live silicon)**:
  - `src/x86_64/avx512_q8_0.S` (`vpdpbusd` EVEX): cleanly assembled and linked into `build/mlx-asm` and `test_kernels`, guarded by `CPUID` + `XGETBV` ZMM OS-save check, but `lintlabs-1` is Comet Lake (AVX2-only).

## Competitive Context (`nanoattention` Handoff Notes for Research)

Reference measurements captured on `hcserver` (Apple M3 Ultra 60-core GPU):
- **Qwen4-35B-A3B (`mlx-asm` Metal 3)**: Base `T=1` `123.7–130.0 tok/s`, live coding `320.2 tok/s`, peak JSON `438.0–448.6 tok/s`, tiled prefill `1,457–1,812 tok/s`.
- **Rach Pradhan's `nanoattention` v0.3.4** (`~/nanoattention-latest` on `hcserver`, tested on `Inkling-2-Mini` 3-pass looped model, M3 Ultra 60-core): Base `~57–64 tok/s`, DFlash2 `v0.3.4` coherent decode `~147.8 tok/s` (`2.59×` speedup), prefill `~1,500–1,570 tok/s`.
- **Note on matched benchmarking**: `nanoattention-latest` on `hcserver` targets `Inkling-2-Mini` / `Flint` / `LFM` checkpoints rather than `Qwen4-35B-A3B` GGUFs. To execute an apples-to-apples 2× head-to-head across **Tokyo SVG, peak JSON, plain decode, and speculative decode**, the next session should either (a) point both engines at the exact same prompt suite on `Qwen4-35B-A3B` (if `qwen4-nano` or a newer `nanoattention` branch supports Qwen4) or (b) add `Inkling` / matched GGUF support and run alternating-arm paired trials.

## Next Highest-Leverage Wins

1. **x86-64 & ARM64 `Q4_0` Batched Prefill (`ai_matmul_q4_0_b4`) + Metal `Q4_0` Shader**: Bring 4-bit zero-copy models to full prefill and Metal GPU parity (halving DRAM weight traffic vs `Q8_0` on Metal for ~500+ tok/s `Qwen3-0.6B` decode).
2. **Fused Multi-Matrix `b4` Prefill Barrier (`ai_matmul_q8_0_b4_multi_mt`)**: Fuse Q+K+V and gate+up prefill projections into single thread-pool barriers (cutting prefill syncs by 60% at 16–20 threads on M3 Ultra).
3. **ARM64 I8MM `smmla` 2-Row `Q8_0` MatVec & Qwen4 Metal `1r/sg` Occupancy Audit**: Apply the same M3 Ultra 60-core occupancy analysis (`1r/sg` on narrow projections, fused SwiGLU+Wdown staging) to `src/metal/qwen4_spec.metal` to push Qwen4-35B-A3B plain decode past 150+ tok/s and Tokyo SVG / JSON speculative decode past 500+ tok/s.
4. **Live AVX-512 VNNI Silicon Verification**: Run `make test && make bench-0_8b` on an AMD Zen 4/5 or Intel Sapphire Rapids host to validate `ai_matvec_q8_0_avx512` and `ai_matmul_q8_0_b4_avx512` empirically.

---

## Glimmer 1.5 (Meta INT4 g256 + DFlash2) Metal 4 & Roofline Optimization (`feat/glimmer-metal4-m5`)

Branched from `0f35531` (`feat/glimmer-meta-int4-batch8`). Targets full parity-verified Metal 4 (`mpp::tensor_ops::matmul2d`) on Apple M5 MacBook Air (10-core GPU + Neural Accelerators, 32 GB, macOS 26.6.2) and Metal 3.2 roofline optimization on Apple M3 Ultra Mac Studio (60-core GPU, 96 GB, macOS 15.6).

### Hardware Ceilings & Active Model Footprint

- **Model active footprint:** Target 52L (`H=6656`, `FF=19968`, `Q=32`, `KV=2`, `V=202048`, Meta INT4 g256) = `13.668 GB` (`53.02 GFLOP` at `M=1`). Draft 5L = `2.109 GB`. Combined DFlash2 step = `15.78 GB` (`482.8 GFLOP` at `M=8`, `968.5 GFLOP` at `M=16`).
- **Empirical hardware peaks (measured non-DCE):**
  - **Apple M3 Ultra (60c, Metal 3.2):** `787.8 GB/s` (96.2% of 819.2 GB/s spec), `19.49 TFLOP/s` (`bfloat8x8 -> f32`), ridge point `M_ridge = 6.38`. Theoretical step floors: `M=1 AR` `17.35 ms` (`57.6 tok/s`), `8u AR` `21.79 ms`, `1u K=8` `24.77 ms`, `1u K=16` `49.69 ms`.
  - **Apple M5 Air (10c, Metal 4):** `134.9 GB/s` (87.8% of 153.6 GB/s spec), `16.00 TFLOP/s` (`matmul2d`), ridge point `M_ridge = 30.6`. Theoretical step floors: `M=1 AR` `101.3 ms` (`9.87 tok/s`), `1u K=8` `117.0 ms`, `1u K=16` `117.0 ms`, `PF M=512` `1624 ms`.

### Roofline Audit (Before `76d60f6` vs After `926d4b2`, `MLXASM_ROOFLINE=1`)

| Host | Workload | Limiter | Base ms/step | Opt ms/step | Base Achieved (% Peak) | Opt Achieved (% Peak) | Delta |
|---|---|---|---:|---:|---:|---:|---:|
| M3 Ultra | `1u AR (M=1)` | BW | `23.611 ms` | `21.690 ms` | `579.2 GB/s (73.5%)` | `630.3 GB/s (80.0%)` | `-1.921 ms (+6.5 pp)` |
| M3 Ultra | `8u AR (M=8)` | Compute | `31.330 ms` | `30.940 ms` | `13.60 TF/s (69.6%)` | `13.73 TF/s (70.4%)` | `-0.390 ms (+0.8 pp)` |
| M3 Ultra | `1u DFlash2 K=8` | Compute | `37.693 ms` | `35.195 ms` | `12.81 TF/s (65.7%)` | `13.72 TF/s (70.4%)` | `-2.498 ms (+4.7 pp)` |
| M3 Ultra | `1u DFlash2 K=16` | Compute | `65.136 ms` | `61.946 ms` | `14.87 TF/s (76.3%)` | `15.63 TF/s (80.2%)` | `-3.190 ms (+3.9 pp)` |
| M3 Ultra | `Prefill M=1024` | Compute | `2892.0 ms` | `2895.8 ms` | `18.10 TF/s (93.0%)` | `18.10 TF/s (93.0%)` | saturated (`93%`) |
| M5 Air | `1u AR (M=1)` | BW | `102.2 ms` | `102.2 ms` | `133.9 GB/s (99.3%)` | `133.9 GB/s (99.3%)` | saturated (`99.3%`) |
| M5 Air | `1u DFlash2 K=8` | BW | `135.5 ms` | `134.8 ms` | `116.5 GB/s (86.4%)` | `117.1 GB/s (86.8%)` | kept on M3 `candC` |
| M5 Air | `1u DFlash2 K=16` | BW | `158.2 ms` | `143.2 ms` | `99.8 GB/s (74.0%)` | `110.2 GB/s (81.7%)` | `-15.06 ms (+7.7 pp)` |
| M5 Air | `Prefill M=512` | Compute | `2549.0 ms` | `2155.7 ms` | `10.20 TF/s (63.8%)` | `12.06 TF/s (75.4%)` | `-393.3 ms (+11.6 pp)` |

Per-phase highlights (`OPT 926d4b2`):
- **M3 Ultra `M=16` (`62.69 ms` unsplit, bubble `-1.32 ms`, host `+0.61 ms`):** `T:FFN_GU` `24.94 ms` (`17.73-17.95 TF/s`, `91.0-92.1%` peak), `T:FFN_Down` `13.20 ms` (`16.76 TF/s`, `86.0%`), `T:QKV+Gate` `6.32 ms` (`15.27 TF/s`), `T:O_proj` `3.52 ms` (`12.90 TF/s`), `T:lm_head+argm` `2.29 ms` (`18.82 TF/s`, `96.6%`), `T:Attn_SWA+Glb` `2.06 ms` (`1.46-1.61x` faster via 2-head zero-SAL `cand_attn_dec_nosal`).
- **M5 Air `M=16` (`143.17 ms` unsplit, host `+0.54 ms`):** `T:FFN_GU` `55.81 ms` (`127.7 GB/s`, `94.7%` peak, `-7.84 ms`), `T:FFN_Down` `32.94 ms` (`108.2 GB/s`, `-3.81 ms`), `T:QKV+Gate` `14.37 ms` (`108.1 GB/s`, `-1.49 ms`), `T:O_proj` `6.31 ms` (`115.9 GB/s`, `-1.79 ms`), `T:lm_head+argm` `5.99 ms` (`115.7 GB/s`), `D:FFN` `8.51 ms` (`120.7 GB/s`, `-1.12 ms`).
- **M5 Air `PF M=512` (`2155.7 ms` unsplit, bubble `-51.7 ms`, host `+1.28 ms`):** `T:FFN_GU` `1127.2 ms` (`12.56 TF/s`, `78.5%`), `T:FFN_Down` `579.0 ms` (`12.22 TF/s`, `76.4%`), `T:QKV+Gate` `252.2 ms` (`12.23 TF/s`), `T:O_proj` `120.3 ms` (`12.07 TF/s`), `T:Attn_SWA+Glb` `87.9 ms` (`4.0%` share, down from `~167 ms`).

### Glimmer 1.5 Iteration Summary

| Wave | Commit | Target | Change | Result | Verdict |
|---|---|---|---|---|---|
| M4 Base | `21b5a72` | M5 Air Metal 4 | Full parity-verified Metal 4 `matmul2d` decode (`M=1/8/16`), staged `M64/M128` prefill, FA2 prefill | Prefill `127.9 -> 159.4 tok/s` (`2.58x` vs M3.2); `M=16` `+19%` | **KEPT** |
| Batch+Q4KV | `76d60f6` | M3U + M5 | Fused greedy `lm_head` argmax PSOs, `candC` `NF=1`, hoisted `M=16` SwiGLU, batched `M=1` attn, adaptive `K=8/16`, opt-in Q4 global KV | M3U `8u` `245.7-246.5 tok/s`; M5 `1u` math `69.9 tok/s` | **KEPT** |
| R1 | `57e2992` | M3 Ultra `M=1` | Zero-SAL 256t 4-row `M=1` GEMV, 32-TG short-ctx `M=1` attn, `MLXASM_ROOFLINE=1` | `23.61 -> 21.69 ms` (`73.5% -> 80.0%` BW); `1u AR` `+7.1% to +7.4%` | **KEPT** |
| R2 | `d17ae4e` | M3 Ultra `M=8/16` | Zero-SAL `c16_ks4` (`QKV/O/GU`), `mg_reduce_xsum16_to_256` + interleaved `SK=13` `FFN_Down`, 2-head `cand_attn_dec_nosal` | `K=8` `-2.50 ms`, `K=16` `-3.19 ms`; `8u` `250.9-251.8 tok/s`; CLI `1u` `+4.8% to +7.4%` | **KEPT** |
| R3 | `926d4b2` | M5 Air Metal 4 | Zero-SAL intra-TG K-split `matmul2d` decode, wide `32x64` staged prefill, 4sg non-transposed 32 KB FA2, M5 `K=16` adaptive start | `K=16` `-15.06 ms` (`74.0% -> 81.7%` BW); `PF512` `-393 ms` (`63.8% -> 75.4%` TF/s); warm `1u` math `+57.6%` vs `candC` | **KEPT** |
| Reverted | n/a | M3U + M5 | `c16_ks4` on `FFN_Down` (`K=19968`), `MLXASM_ATTN_8ROW=1` default on M3U, `peel` split, `BK=128` staged, `deq32_tg_fast`, `hasMgMetal4Dec8` default ON on M5 | Regressed latency or accuracy; `hasMgMetal4Dec8` (`139.9 ms`) stayed slower than M3 `candC` (`134.8 ms`) | **REVERTED / OPT-IN** |

### Alternating 5-Trial A/B Benchmarks (`BASE 76d60f6` vs `OPT 926d4b2`)

**Apple M3 Ultra (Mac Studio, `--serve`, `ctx=4096`):**

| Case | `BASE (76d60f6)` med `[min..max]` | `OPT (926d4b2)` med `[min..max]` | Delta | Parity |
|---|---|---|---:|---|
| `1u_ar_math` | `40.62 [40.55..40.67]` | `43.50 [43.47..43.52]` | `+7.09%` | EXACT |
| `1u_ar_code` | `40.69 [40.65..40.77]` | `43.62 [43.61..43.66]` | `+7.21%` | 1 FP tie-break @char 412 |
| `1u_code` (DF2) | `143.00 [142.92..143.24]` | `148.26 [148.12..148.26]` | `+3.68%` | EXACT |
| `1u_json` (DF2) | `124.54 [124.30..124.78]` | `129.23 [129.15..129.51]` | `+3.76%` | EXACT |
| `2u_math` (DF2) | `207.31 [207.14..207.44]` | `214.89 [214.82..214.99]` | `+3.65%` | EXACT |
| `4u_math` (DF2) | `239.34 [239.10..239.57]` | `248.76 [248.68..248.83]` | `+3.94%` | EXACT |
| `8u_math` (DF2) | `245.68 [245.48..246.17]` | `250.93 [250.28..251.03]` | `+2.14%` | EXACT |
| `8u_code` (DF2) | `246.48 [246.41..246.70]` | `251.84 [251.79..252.03]` | `+2.17%` | tail `M=1` FP tie-break |
| `1u_math` (DF2, CLI 128t) | `144.80 [144.60..144.90]` | `155.50 [155.30..155.80]` | `+7.39%` | exact AR match |

**Apple M5 MacBook Air (continuous 8.5-minute sweep, cold through sustained warm thermals):**

| Case | Thermal State | `BASE (76d60f6)` med `[min..max]` | `OPT (926d4b2)` med `[min..max]` | Delta | Parity |
|---|---|---|---:|---:|---|
| `1u_AR_math` | Cold | `9.80 [9.70..9.80]` | `9.80 [9.50..9.80]` | `+0.00%` | EXACT |
| `1u_DF_math_128t` | Cold | `69.90 [69.20..70.00]` | `73.80 [72.80..74.50]` | `+5.58%` | EXACT |
| `1u_DF_code_gen` | Ramp | `25.50 [22.70..31.00]` | `25.10 [23.50..28.10]` | `-1.57%` (`OPT` won warm pairs) | EXACT |
| `1u_DF_json_tool` | Warm | `24.10 [23.30..24.60]` | `27.80 [27.70..28.30]` | `+15.35%` | EXACT |
| `PF_522t` | Warm (Cold `225.7`) | `156.50 [152.80..158.10]` | `167.60 [166.70..172.80]` | `+7.09%` | EXACT |
| `PF_2K` | Warm | `152.40 [150.70..152.70]` | `168.90 [167.70..169.70]` | `+10.83%` | EXACT |
| `1u_DF_math` vs `candC` M3.2 | Warm sustained | `34.40 [33.80..35.10]` | `54.20 [50.30..57.80]` | `+57.56%` | EXACT |

### Locked Defaults & Runtime Flags

- **Enabled by default on Apple M5 (macOS 26+):** Metal 4 prefill (`hasMgMetal4`), 4sg 32 KB FA2 prefill (`hasMgMetal4Attn`), `M=9..16` zero-SAL decode (`hasMgMetal4Dec16`, `hasMgMetal4NoSal`), adaptive `K=16` start preserving `tree_mode`.
- **Opt-in on M5 (parity-verified):** `MLXASM_MG_M4_DEC8=1` (`M=2..8` Metal 4 decode, off by default because Metal 3.2 `candC` is faster on fanless M5 Air), `MLXASM_MG_M4_M1=1` (`M=1` Metal 4 decode, off by default because Metal 3.2 `mg_q4_gemv_m1` is at `99.3%` BW), `MLXASM_KV_Q4=1` (Meta Q4_1 group-32 global KV on the 13 global layers).
- **Enabled by default on M3 Ultra (macOS 15+ / large GPU):** Zero-SAL `M=1` GEMV + 32-TG short-ctx attn, `MLXASM_CANDC_C16=1` zero-SAL `c16_ks4` (`QKV/O/GU`) + `mg_reduce_xsum16_to_256` + `cand_attn_dec_nosal`, fused greedy `lm_head` argmax, batched multi-slot `M=1` attn.
- **Diagnostics:** `MLXASM_ROOFLINE=1` prints per-phase GPU ms, GB/s, TFLOP/s, unsplit command-buffer bubble, and host overhead.

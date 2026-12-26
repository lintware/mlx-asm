# PixRenderer for Apple Silicon (MLX + Metal)

Port of the streaming model of [Enderfga/PixRenderer](https://github.com/Enderfga/PixRenderer) (commit `573aeb6`, arXiv 2612.41443). It turns a structure video into finished video, 9 frames in the first block and 12 in every later one, at a fixed memory size and without a VAE.

> **GPU speed is not measured yet.** The port was written on a Linux machine. Numerical results below come from the CPU. The Metal kernels ran on an emulator only, so neither their speed nor their compilation by Apple's compiler is proven. `bench.py` measures all of that in one command.

## Files

| File | Content |
|---|---|
| `pipeline.py` | `PixRenderer`, `Stream`: blocks, four denoising steps, saving to memory |
| `transformer.py` | 30-layer DiT, 3072 wide, 24 heads, interval head |
| `memory.py` | Ring buffer of keys and values, bfloat16 or int8 with one scale per row |
| `encoders.py`, `readout.py` | Structure encoder, appearance encoder, pixel readout |
| `text_encoder.py` | umT5-XXL, one block in memory at a time, with a prompt cache on disk |
| `ops.py`, `metal_ops.py`, `kernels.py` | The same operations in plain MLX and as fused Metal kernels |
| `convert.py`, `render.py`, `bench.py`, `verify.py` | Commands |
| `host_blas.py` | Faster CPU arithmetic for `verify.py` on machines without Metal |

## Use

```bash
hf download Enderfga/PixRenderer --include "config.json" "streaming/*" "encoders/*" --local-dir weights
hf download Wan-AI/Wan2.2-TI2V-5B --include "models_t5*" "google/*" --local-dir wan

python -m pixrenderer_mlx.convert text wan text_mlx
python -m pixrenderer_mlx.convert renderer weights weights_q8 --bits 8

python -m pixrenderer_mlx.render --weights weights_q8 --kv-bits 8 --text-encoder text_mlx \
  --structure coast/structure.mp4 --first-frame coast/morning.jpg --prompt coast/morning.txt --out render.mp4
```

Converting the text encoder needs PyTorch once. A prompt is encoded once, and then `--text-encoder` can be left out.

```python
from pixrenderer_mlx import PixRenderer

renderer = PixRenderer.from_pretrained("weights_q8")
stream = renderer.stream(text=embeddings, first_frame=image, kv_bits=8)
while running:
    show(stream.render(engine.capture(stream.next_frames)))
    stream.save()
```

## Benchmark on a Mac

```bash
python -m pixrenderer_mlx.bench --weights weights --blocks 3 --out bench-out
```

It runs each variant in its own process and writes first-block time, time per 12-frame block, FPS, weights, stream memory, peak memory and PSNR against the plain MLX baseline. It refuses to start on battery. `--structure`, `--first-frame` and `--text` (a file from the prompt cache) replace the synthetic inputs.

| Variant | Kernels | Weights | Memory |
|---|---|---|---|
| `baseline` | MLX | bfloat16 | bfloat16 |
| `metal` | fused | bfloat16 | bfloat16 |
| `metal-q8` | fused | int8 | bfloat16 |
| `metal-q8-kv8` | fused | int8 | int8 |
| `metal-q8-kv8-fast` | fused, three steps | int8 | int8 |
| `mlx-q8` | MLX | int8 | bfloat16 |
| `auto-q8-kv8` | chosen by chip | int8 | int8 |

`auto` uses the fused matrix and attention kernels up to M4. From M5 on it leaves both to MLX, whose own kernels can use the neural accelerators. That choice is an assumption until it is measured.

## What was optimized

| Change | Exact? |
|---|---|
| Swizzled 64x64x32 GEMM with bias, GELU, gated residual and head split fused into its end | up to rounding |
| Row norms fused with AdaLN, residual, gate, RoPE and head split, three passes over 3072 channels | up to rounding |
| FlashAttention-2 with grouped QK loads. It reads several stretches of the ring without a copy | up to rounding |
| 24576x3072 head contracted once per known time interval (151 MB to 19 MB) | yes |
| Prefix keys copied only when a stream passes 38 latent frames, and only their 44 time channels (1.14 GB to 0.39 GB) | yes |
| Ring sized to the clip when its length is known | yes |
| Queries of the last layer skipped in passes that only fill the memory | yes |
| Text encoder read block by block, without padding | yes |
| int8 weights in the DiT blocks (group 64) | no |
| int8 keys and values. The scale leaves room for the later rotation | no |
| Edge padding, SiLU, 2x upsampling and warp of the readout as single kernels | up to rounding |

## Tests

```bash
PIXRENDERER_REFERENCE=/path/to/PixRenderer OMP_NUM_THREADS=1 python -m pytest -n 4 pixrenderer_mlx/tests
```

`test_parity.py` runs small random models next to the original PyTorch code. `test_kernels.py` uses the GPU on a Mac. Elsewhere it compiles the kernel sources for the CPU with `ziglang` and runs them with emulated threadgroups, SIMD groups and barriers.

## Results

Measured on 26 December 2026 on an AMD Ryzen CPU with the published weights, `examples/coast` with `morning.jpg`, 1280x704, 21 frames, and the same noise for both programs.

| Part | Compared with | Max error | Cosine |
|---|---|---:|---:|
| Structure encoder, float32 | PyTorch float32 | 1.8e-5 | 1.0000000 |
| Appearance encoder, float32 | PyTorch float32 | 9e-6 | 1.0000000 |
| Readout, float32 | PyTorch float32 | 1.6e-5 | 1.0000000 |
| Structure encoder, float16 (default) | PyTorch float32 | 0.0080 | 0.9999995 |
| Structure encoder, bfloat16 (official) | PyTorch float32 | 0.0926 | 0.9999660 |
| Text encoder | PyTorch float32 | 0.0039 | 0.9999986 |
| Official bfloat16 text encoder | PyTorch float32 | | 0.9988416 |

Finished frames against the official bfloat16 program:

| Port | First 9 frames | Next 12 frames |
|---|---:|---:|
| bfloat16 weights and memory | 47.22 dB | 42.84 dB |
| int8 weights and memory | 46.43 dB | 39.31 dB |

Two blocks do not show how errors grow over a long stream. In this check `host_blas.py` did the matrix products, convolutions, attention and GELU, and the transformer computed in float32.

| Size | Official | Port, int8 |
|---|---:|---:|
| Renderer on disk | 10.29 GB | 5.51 GB |
| Stream memory, any length | 11.2 GB | 5.1 GB, 5.5 GB after 38 latent frames |
| Stream memory, `fast` | 7.9 GB | 3.5 GB, 3.9 GB after 38 latent frames |
| Text encoder while encoding | 11.4 GB | 0.58 GB |

The stream memory is computed from the buffer shapes.

### Speed limit

A full block needs about 277 TFLOP: five passes of 50 and one of 27. At the 21.47 TFLOP/s that the Wan Animate-2 work gives as the ceiling of an M3 Ultra, that is at least 12.9 s for 12 frames, or 0.93 FPS. With `fast` it is 192 TFLOP and 1.34 FPS. These are calculated limits, not measurements.

## License

PixRenderer and its weights are Apache 2.0, and so is Wan2.2, from which the transformer and the text encoder come. The interval head follows AnyFlow 2.0 by NVIDIA (Apache 2.0). This folder is a changed version of that work.

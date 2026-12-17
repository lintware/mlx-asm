import os
import subprocess
import time
import numpy as np
from PIL import Image
import mlx.core as mx
import mlx.nn as nn

from .model import WanModel, build_loxi_rope_tables
from .vae import WanVAE

TIMESTEPS = (1000.0, 937.5, 833.3333, 625.0, 0.0)


def center_rescale_crop_keep_ratio(image, target_size, mode="crop", fill_color=(255, 255, 255)):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if isinstance(target_size, int):
        target_h = target_w = target_size
    else:
        target_h, target_w = target_size
    w, h = image.size
    if mode == "crop":
        scale = max(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return image.crop((left, top, left + target_w, top + target_h))
    if mode == "pad":
        scale = min(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = image.resize((new_w, new_h), resample=Image.BICUBIC)
        mode_str = image.mode if image.mode in ("RGB", "RGBA") else "RGB"
        canvas = Image.new(mode_str, (target_w, target_h), fill_color)
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y), mask=resized if resized.mode == "RGBA" else None)
        return canvas.convert("RGB")
    raise ValueError(f"Unsupported mode: {mode}")


def preprocess_frame(pil_or_rgb, height, width, mode="crop"):
    img = center_rescale_crop_keep_ratio(pil_or_rgb, (height, width), mode=mode)
    if img.size != (width, height):
        img = img.resize((width, height), resample=Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return arr


def probe_video_info(video_path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames",
        "-of",
        "csv=p=0",
        video_path,
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = out.split(",")
    w, h = int(parts[0]), int(parts[1])
    rate_parts = parts[2].split("/")
    fps = float(rate_parts[0]) / float(rate_parts[1]) if len(rate_parts) == 2 else float(parts[2])
    audio_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        video_path,
    ]
    audio_out = subprocess.check_output(audio_cmd, text=True).strip()
    has_audio = bool(audio_out)
    return {"width": w, "height": h, "fps": fps, "has_audio": has_audio}


def iter_video_frames(video_path, max_frames=None):
    info = probe_video_info(video_path)
    w, h = info["width"], info["height"]
    frame_bytes = w * h * 3
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        video_path,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    count = 0
    try:
        while True:
            if max_frames is not None and count >= max_frames:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            count += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


class FFmpegStreamWriter:
    def __init__(self, output_path, width, height, fps, audio_source=None):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if audio_source is not None:
            cmd.extend(
                [
                    "-i",
                    audio_source,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                ]
            )
        else:
            cmd.append("-an")
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output_path,
            ]
        )
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write_frame(self, rgb_u8):
        self.proc.stdin.write(np.ascontiguousarray(rgb_u8, dtype=np.uint8).tobytes())

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")


def _resolve_dtype(dtype_name):
    if dtype_name == "bfloat16":
        return mx.bfloat16
    if dtype_name == "float16":
        return mx.float16
    if dtype_name == "float32":
        return mx.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _quantize_dit_blocks(model, bits, group_size=64):
    def predicate(path, module):
        if not isinstance(module, nn.Linear):
            return False
        if not path.startswith("blocks."):
            return False
        if "cross_attn.k" in path or "cross_attn.v" in path:
            return False
        return True

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)
    return model


class StreamingSession:
    def __init__(self, pipeline, ref_image, height, width, seed=43):
        self.pipeline = pipeline
        self.height = height
        self.width = width
        self.h_p = height // 16
        self.w_p = width // 16
        self.frame_len = self.h_p * self.w_p
        self.dtype = pipeline.dtype
        self.rope_tables = build_loxi_rope_tables(height, width, head_dim=128)
        mx.random.seed(seed)

        self.pipeline.vae.clear_cache()
        ref_arr = preprocess_frame(ref_image, height, width, mode="pad")
        ref_in = mx.array(ref_arr[None, None, :, :, :]).astype(self.dtype)
        self.ref_latent = self.pipeline.vae.encode_single(ref_in)
        mx.eval(self.ref_latent)

        num_layers = self.pipeline.high_noise.num_layers
        cache_len = self.frame_len * 8
        self.kv_k = [
            [mx.zeros((1, 12, cache_len, 128), dtype=self.dtype) for _ in range(num_layers)]
            for _ in range(len(TIMESTEPS) - 1)
        ]
        self.kv_v = [
            [mx.zeros((1, 12, cache_len, 128), dtype=self.dtype) for _ in range(num_layers)]
            for _ in range(len(TIMESTEPS) - 1)
        ]
        self.chunk_id = 0
        self.pending_frames = []
        self.stats = []

    def _encode_cond_chunk(self, frames_list):
        arr = np.stack(frames_list, axis=0)[None, :, :, :, :]
        x = mx.array(arr).astype(self.dtype)
        return self.pipeline.vae.encode_stream_chunk(x)

    def _denoise_chunk(self, cond_latent, start_idx, f_len, external_noises=None):
        lh = self.height // 8
        lw = self.width // 8
        if external_noises is not None:
            noise = external_noises[0]
        else:
            noise = mx.random.normal((1, f_len, lh, lw, 16)).astype(self.dtype)
        latent = noise
        rope_key = min(start_idx, 6)
        qk_freqs = self.rope_tables[rope_key]
        sf_start = self.frame_len * 2

        for i in range(len(TIMESTEPS) - 1):
            t_cur = TIMESTEPS[i]
            t_next = TIMESTEPS[i + 1]
            model = self.pipeline.high_noise if t_cur >= 834.0 else self.pipeline.low_noise
            if start_idx == 0:
                inp = mx.concatenate([self.ref_latent, latent, cond_latent], axis=1)
            else:
                inp = mx.concatenate([latent, cond_latent], axis=1)

            out_frame_slice = (1, 1 + f_len) if start_idx == 0 else (0, f_len)
            pred, new_k, new_v = model(
                inp,
                t_cur,
                qk_freqs,
                self.kv_k[i],
                self.kv_v[i],
                rope_key,
                out_frame_slice=out_frame_slice,
            )
            self.kv_k[i] = new_k
            self.kv_v[i] = new_v

            if i in (1, 3):
                for lid in range(model.num_layers):
                    self.kv_k[i - 1][lid] = mx.concatenate(
                        [self.kv_k[i - 1][lid][:, :, :sf_start, :], new_k[lid][:, :, sf_start:, :]],
                        axis=2,
                    )
                    self.kv_v[i - 1][lid] = mx.concatenate(
                        [self.kv_v[i - 1][lid][:, :, :sf_start, :], new_v[lid][:, :, sf_start:, :]],
                        axis=2,
                    )

            noise_pred = pred
            x0_pred = latent.astype(mx.float32) - noise_pred.astype(mx.float32) * (t_cur / 1000.0)
            if t_next > 0.0:
                if external_noises is not None:
                    eps = external_noises[i + 1].astype(mx.float32)
                else:
                    eps = mx.random.normal(x0_pred.shape).astype(mx.float32)
                latent = ((1.0 - t_next / 1000.0) * x0_pred + eps * (t_next / 1000.0)).astype(self.dtype)
            else:
                latent = x0_pred.astype(self.dtype)
            if i in (1, 3):
                mx.async_eval(latent, self.kv_k[i], self.kv_v[i], self.kv_k[i - 1], self.kv_v[i - 1])
            else:
                mx.async_eval(latent, self.kv_k[i], self.kv_v[i])
        mx.eval(latent)
        return latent

    def push_frame(self, rgb_u8):
        self.pending_frames.append(preprocess_frame(rgb_u8, self.height, self.width, mode="crop"))
        needed = 5 if self.chunk_id == 0 else 4
        if len(self.pending_frames) < needed:
            return None
        frames = self.pending_frames[:needed]
        self.pending_frames = self.pending_frames[needed:]
        return self.process_chunk_frames(frames)

    def process_chunk_frames(self, preproc_frames, external_noises=None):
        t0 = time.perf_counter()
        if self.chunk_id == 0:
            c0 = self._encode_cond_chunk(preproc_frames[:1])
            c1 = self._encode_cond_chunk(preproc_frames[1:5])
            cond_latent = mx.concatenate([c0, c1], axis=1)
            start_idx = 0
            f_len = 2
        else:
            cond_latent = self._encode_cond_chunk(preproc_frames[:4])
            start_idx = self.chunk_id + 1
            f_len = 1
        mx.eval(cond_latent)
        t1 = time.perf_counter()

        latent = self._denoise_chunk(cond_latent, start_idx, f_len, external_noises=external_noises)
        t2 = time.perf_counter()

        decoded = self.pipeline.vae.decode_stream_chunk(latent)
        mx.eval(decoded)
        t3 = time.perf_counter()

        out_np = np.array((decoded[0].astype(mx.float32) + 1.0) * 127.5)
        out_u8 = np.clip(np.round(out_np), 0, 255).astype(np.uint8)
        in_u8 = np.clip(np.round((np.stack(preproc_frames, axis=0) + 1.0) * 127.5), 0, 255).astype(np.uint8)

        rec = {
            "chunk_id": self.chunk_id,
            "num_frames": int(out_u8.shape[0]),
            "encode_ms": (t1 - t0) * 1000.0,
            "dit_ms": (t2 - t1) * 1000.0,
            "decode_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }
        self.stats.append(rec)
        self.chunk_id += 1
        return out_u8, in_u8, rec


class LoxiEditPipeline:
    def __init__(
        self,
        ckpt_dir,
        context_path=None,
        dtype="bfloat16",
        quant_bits=None,
        fuse_qkv=True,
        use_metal=True,
        use_sla=False,
        sla_topk=0.15,
    ):
        self.ckpt_dir = ckpt_dir
        self.dtype = _resolve_dtype(dtype)
        self.use_metal = use_metal
        mx.set_cache_limit(16 * 1024 * 1024 * 1024)
        manifest_path = os.path.join(ckpt_dir, "mlx_manifest.json")
        if os.path.exists(manifest_path):
            import json
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            self.dtype = _resolve_dtype(manifest["dtype"])
            m_quant = manifest.get("quant_bits")
            m_fuse = manifest.get("fuse_qkv", True)
            self.vae = WanVAE(z_dim=16, dtype=self.dtype, use_metal=use_metal)
            self.vae.load_mlx_weights(os.path.join(ckpt_dir, "vae.safetensors"))
            self.high_noise = WanModel.from_mlx_converted(
                os.path.join(ckpt_dir, "high_noise.safetensors"),
                manifest["high_config"],
                manifest["high_timesteps"],
                dtype=self.dtype,
                quant_bits=m_quant,
                fuse_qkv=m_fuse,
                use_metal=use_metal,
                use_sla=use_sla,
                sla_topk=sla_topk,
            )
            self.low_noise = WanModel.from_mlx_converted(
                os.path.join(ckpt_dir, "low_noise.safetensors"),
                manifest["low_config"],
                manifest["low_timesteps"],
                dtype=self.dtype,
                quant_bits=m_quant,
                fuse_qkv=m_fuse,
                use_metal=use_metal,
                use_sla=use_sla,
                sla_topk=sla_topk,
            )
            mx.eval(self.vae.parameters(), self.high_noise.parameters(), self.low_noise.parameters())
            return

        if context_path is None:
            context_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "replace.npz")
        ctx_np = np.load(context_path)["context"]
        context = mx.array(ctx_np).astype(self.dtype)

        self.vae = WanVAE(z_dim=16, dtype=self.dtype, use_metal=use_metal)
        self.vae.load_pytorch_weights(os.path.join(ckpt_dir, "Wan2.1_VAE.pth"))
        mx.eval(self.vae.parameters())

        self.high_noise = WanModel.from_pretrained(
            os.path.join(ckpt_dir, "high_noise_model"),
            dtype=self.dtype,
            use_metal=use_metal,
            use_sla=use_sla,
            sla_topk=sla_topk,
        )
        self.low_noise = WanModel.from_pretrained(
            os.path.join(ckpt_dir, "low_noise_model"),
            dtype=self.dtype,
            use_metal=use_metal,
            use_sla=use_sla,
            sla_topk=sla_topk,
        )

        if fuse_qkv:
            self.high_noise.fuse_qkv()
            self.low_noise.fuse_qkv()

        self.high_noise.precompute_context(context)
        self.low_noise.precompute_context(context)

        if quant_bits in (4, 8):
            _quantize_dit_blocks(self.high_noise, bits=quant_bits)
            _quantize_dit_blocks(self.low_noise, bits=quant_bits)

        for t_val in (1000.0, 937.5):
            self.high_noise.compute_time_embed(t_val)
        for t_val in (833.3333, 625.0):
            self.low_noise.compute_time_embed(t_val)

        mx.eval(self.high_noise.parameters(), self.low_noise.parameters())

    def start_stream(self, ref_image, height=832, width=480, seed=43):
        if isinstance(ref_image, str):
            ref_image = Image.open(ref_image).convert("RGB")
        return StreamingSession(self, ref_image, height, width, seed=seed)

    def run_video(
        self,
        video_path,
        image_path,
        output_path,
        height=832,
        width=480,
        max_chunks=None,
        seed=43,
        side_by_side=True,
        keep_audio=True,
        dura_print=False,
    ):
        assert height % 16 == 0 and width % 16 == 0
        info = probe_video_info(video_path)
        fps = info["fps"]
        max_frames = (5 + (max_chunks - 1) * 4) if max_chunks is not None else None
        session = self.start_stream(image_path, height=height, width=width, seed=seed)

        out_w = width * 2 if side_by_side else width
        writer = None
        if output_path:
            audio_src = video_path if (keep_audio and info["has_audio"]) else None
            writer = FFmpegStreamWriter(output_path, out_w, height, fps, audio_source=audio_src)

        total_frames = 0
        try:
            for frame_rgb in iter_video_frames(video_path, max_frames=max_frames):
                res = session.push_frame(frame_rgb)
                if res is None:
                    continue
                out_u8, in_u8, rec = res
                total_frames += rec["num_frames"]
                if dura_print:
                    print(
                        f"chunk {rec['chunk_id']:02d} ({rec['num_frames']}f): "
                        f"enc={rec['encode_ms']:.1f}ms dit={rec['dit_ms']:.1f}ms "
                        f"dec={rec['decode_ms']:.1f}ms total={rec['total_ms']:.1f}ms "
                        f"({rec['num_frames'] / (rec['total_ms'] / 1000.0):.2f} fps)"
                    )
                if writer is not None:
                    for i in range(out_u8.shape[0]):
                        if side_by_side:
                            combined = np.concatenate([in_u8[i], out_u8[i]], axis=1)
                            writer.write_frame(combined)
                        else:
                            writer.write_frame(out_u8[i])
                if max_chunks is not None and session.chunk_id >= max_chunks:
                    break
        finally:
            if writer is not None:
                writer.close()

        steady = session.stats[1:] if len(session.stats) > 1 else session.stats
        mean_chunk_ms = float(np.mean([r["total_ms"] for r in steady])) if steady else 0.0
        mean_enc_ms = float(np.mean([r["encode_ms"] for r in steady])) if steady else 0.0
        mean_dit_ms = float(np.mean([r["dit_ms"] for r in steady])) if steady else 0.0
        mean_dec_ms = float(np.mean([r["decode_ms"] for r in steady])) if steady else 0.0
        mean_frames = float(np.mean([r["num_frames"] for r in steady])) if steady else 1.0
        steady_fps = (mean_frames / (mean_chunk_ms / 1000.0)) if mean_chunk_ms > 0 else 0.0
        ms_per_frame = (mean_chunk_ms / mean_frames) if mean_frames > 0 else 0.0
        peak_mem_gb = mx.get_peak_memory() / (1024.0 ** 3)
        return {
            "chunks": len(session.stats),
            "frames": total_frames,
            "steady_fps": steady_fps,
            "steady_ms_per_frame": ms_per_frame,
            "steady_chunk_ms": mean_chunk_ms,
            "steady_encode_ms": mean_enc_ms,
            "steady_dit_ms": mean_dit_ms,
            "steady_decode_ms": mean_dec_ms,
            "peak_memory_gb": peak_mem_gb,
            "per_chunk": session.stats,
        }

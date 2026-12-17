#!/usr/bin/env python3
import argparse
import json
import math
import os
import shutil
import subprocess
import time
import av
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from transformers import CLIPVisionModel
from wan_animate2_mlx import WanAnimate2KVCache, WanAnimate2Transformer3DModel
from wan_vae_mlx import MLXWanVAEWrapper

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.exists(cand):
            return cand
    return None


def round16(v):
    return max(16, int(round(v / 16.0)) * 16)


def read_video_rgb(path, target_fps=16, target_w=0, target_h=0):
    c = av.open(path)
    stream = c.streams.video[0]
    src_fps = float(stream.average_rate) if stream.average_rate else float(target_fps)
    raw = []
    for f in c.decode(video=0):
        raw.append(f.to_ndarray(format="rgb24"))
    c.close()
    arr = np.stack(raw, axis=0)
    if target_fps > 0 and abs(src_fps - target_fps) > 0.25:
        n_out = max(1, int(round(len(arr) * float(target_fps) / src_fps)))
        idx = np.clip(np.round(np.linspace(0, len(arr) - 1, n_out)).astype(np.int64), 0, len(arr) - 1)
        arr = arr[idx]
    h0, w0 = arr.shape[1], arr.shape[2]
    tw = round16(target_w) if target_w > 0 else round16(w0)
    th = round16(target_h) if target_h > 0 else round16(h0)
    if tw != w0 or th != h0:
        resized = []
        for frame in arr:
            img = Image.fromarray(frame)
            img = fit_image(img, th, tw, mode="cover")
            resized.append(np.array(img))
        arr = np.stack(resized, axis=0)
    return arr, tw, th


def fit_image(img, target_h, target_w, mode="smart"):
    w, h = img.size
    if w == target_w and h == target_h:
        return img
    if mode == "letterbox":
        scale = min(target_w / w, target_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img_r = img.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
        canvas.paste(img_r, ((target_w - nw) // 2, (target_h - nh) // 2))
        return canvas
    scale = max(target_w / w, target_h / h)
    nw, nh = max(target_w, int(round(w * scale))), max(target_h, int(round(h * scale)))
    img_r = img.resize((nw, nh), Image.BICUBIC)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 4 if mode == "smart" else (nh - target_h) // 2
    return img_r.crop((x0, y0, x0 + target_w, y0 + target_h))


def write_video_rgb(path, frames_u8, fps=16):
    c = av.open(path, mode="w")
    s = c.add_stream("libx264", rate=fps)
    s.width = frames_u8.shape[2]
    s.height = frames_u8.shape[1]
    s.pix_fmt = "yuv420p"
    s.options = {"crf": "16", "preset": "medium"}
    for arr in frames_u8:
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in s.encode(vf):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()


def mux_audio(video_only_path, src_video_path, out_path):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        os.replace(video_only_path, out_path)
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        video_only_path,
        "-i",
        src_video_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        out_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode == 0 and os.path.exists(out_path):
        os.remove(video_only_path)
        return True
    os.replace(video_only_path, out_path)
    return False


def get_i2v_mask(lat_t, lat_h, lat_w, mask_len=1):
    msk = np.zeros((1, (lat_t - 1) * 4 + 1, lat_h, lat_w), dtype=np.float32)
    msk[:, :mask_len] = 1.0
    msk = np.concatenate([np.repeat(msk[:, 0:1], 4, axis=1), msk[:, 1:]], axis=1)
    msk = msk.reshape(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    return msk.transpose(0, 2, 1, 3, 4)[0]


def encode_vae(vae, vid_pt):
    with torch.no_grad():
        lat = vae.encode(vid_pt.to(vae.device, vae.dtype)).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, 16, 1, 1, 1)
    return ((lat - mean) / std).float().cpu().numpy()


def decode_vae(vae, lat_np):
    lat = torch.from_numpy(lat_np).to(vae.device, vae.dtype)
    mean = torch.tensor(vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(1, 16, 1, 1, 1)
    lat = lat * std + mean
    with torch.no_grad():
        vid = vae.decode(lat).sample
    return vid.float().cpu()


def clip_encode(clip_model, tensor_chw):
    t = F.interpolate(tensor_chw.unsqueeze(0), size=(224, 224), mode="bicubic", align_corners=False)
    t = t * 0.5 + 0.5
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    t = (t - mean) / std
    with torch.no_grad():
        out = clip_model(pixel_values=t.to(clip_model.device, clip_model.dtype), output_hidden_states=True)
    return out.hidden_states[-2].float().cpu().numpy()


def compute_psnr(pred_u8, ref_path):
    ref_frames, _, _ = read_video_rgb(ref_path, target_fps=0, target_w=pred_u8.shape[2], target_h=pred_u8.shape[1])
    n = min(len(pred_u8), len(ref_frames))
    psnrs = []
    for i in range(n):
        mse = float(np.mean((pred_u8[i].astype(np.float64) - ref_frames[i].astype(np.float64)) ** 2))
        psnrs.append(100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs)), n


def parse_args():
    p = argparse.ArgumentParser(description="Fast Metal 3 Wan 2.2 Animate-2 14B MLX Runner")
    p.add_argument("--video", required=True, help="Driving input video path")
    p.add_argument("--ref", required=True, help="Reference character image path")
    p.add_argument("--out", required=True, help="Output MP4 path")
    p.add_argument("--width", type=int, default=0, help="Target width (0 = auto from video)")
    p.add_argument("--height", type=int, default=0, help="Target height (0 = auto from video)")
    p.add_argument("--fit", choices=["smart", "cover", "letterbox"], default="smart", help="Reference fit mode")
    p.add_argument("--fps", type=int, default=16, help="Output frames per second")
    p.add_argument("--steps", type=int, default=4, help="Denoising steps (4, 6, or 8)")
    p.add_argument("--seg-len", type=int, default=81, help="Frames per segment")
    p.add_argument("--prev-cond", type=int, default=5, help="Overlap conditioning frames between segments")
    p.add_argument("--max-segments", type=int, default=0, help="Max segments to render (0 = all)")
    p.add_argument("--sparse-density", type=float, default=0.20, help="Block-sparse attention density")
    p.add_argument("--step0-density", type=float, default=-1.0, help="Optional denser step-0 density")
    p.add_argument("--vae-dtype", choices=["float32", "float16", "bfloat16"], default="float32", help="VAE dtype on MPS")
    p.add_argument("--vae-tiling", action="store_true", help="Enable spatial VAE tiling for high resolutions")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--base-dir", default="/Users/hcserver/wan-animate2-mlx", help="Model base directory")
    p.add_argument("--no-audio", action="store_true", help="Disable automatic audio muxing")
    p.add_argument("--psnr-ref", default="", help="Optional reference MP4 to compute PSNR against")
    p.add_argument("--ckpt-dir", default="", help="Optional directory to checkpoint finished segments")
    p.add_argument("--vae-backend", choices=["mlx", "mps"], default="mlx", help="VAE backend")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    base = os.path.expanduser(args.base_dir)
    hf_dir = os.path.join(base, "hf_model")
    ckpt_dir = os.path.join(base, "ckpt_mlx_q8")

    pe = np.load(os.path.join(base, "prompt_embeds.npz"))
    prompt_embeds = mx.array(pe["prompt_embeds"][None, ...], dtype=mx.bfloat16)
    prompt_ref_embeds = mx.array(pe["prompt_ref_embeds"][None, ...], dtype=mx.bfloat16)

    frames, width, height = read_video_rgb(
        os.path.expanduser(args.video),
        target_fps=args.fps,
        target_w=args.width,
        target_h=args.height,
    )
    orig_n = len(frames)
    seg_len = args.seg_len
    prev_cond = args.prev_cond
    eff_seg = seg_len - prev_cond
    total_segments = max(1, math.ceil((orig_n - prev_cond) / eff_seg))
    num_segments = min(total_segments, args.max_segments) if args.max_segments > 0 else total_segments
    needed = num_segments * eff_seg + prev_cond
    if orig_n < needed:
        pad_n = needed - orig_n
        rev = frames[-2::-1] if orig_n > 1 else frames
        pad = np.resize(rev, (pad_n, height, width, 3))
        frames_padded = np.concatenate([frames, pad], axis=0)
    else:
        frames_padded = frames[:needed]

    print(
        f"Loaded driving video: {orig_n} frames, {width}x{height} @ {args.fps}fps | "
        f"segments={num_segments}/{total_segments}, steps={args.steps}, prev_cond={prev_cond}, "
        f"sparse={args.sparse_density:.2f}, fit={args.fit}",
        flush=True,
    )

    vid_pt = torch.from_numpy(frames_padded).permute(3, 0, 1, 2).float() / 127.5 - 1.0
    ref_img = fit_image(Image.open(os.path.expanduser(args.ref)).convert("RGB"), height, width, mode=args.fit)
    ref_pt = torch.from_numpy(np.array(ref_img)).permute(2, 0, 1).float() / 127.5 - 1.0

    device = torch.device("mps")
    clip = CLIPVisionModel.from_pretrained(os.path.join(hf_dir, "image_encoder"), torch_dtype=torch.float16).to(device).eval()
    img_clip = mx.array(clip_encode(clip, ref_pt), dtype=mx.bfloat16)
    cond_clip = mx.array(clip_encode(clip, vid_pt[:, 0]), dtype=mx.bfloat16)
    del clip
    torch.mps.empty_cache()

    if args.vae_backend == "mlx":
        vae_mlx = MLXWanVAEWrapper(os.path.join(hf_dir, "vae/diffusion_pytorch_model.safetensors"), dtype=mx.float16)
        vae = None
        ref_img_lat = vae_mlx.encode_bcthw(ref_pt.unsqueeze(0).unsqueeze(2).numpy())[0]
    else:
        vae_mlx = None
        vae_dt_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        vae = AutoencoderKLWan.from_pretrained(os.path.join(hf_dir, "vae"), torch_dtype=vae_dt_map[args.vae_dtype]).to(device).eval()
        if args.vae_tiling and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        ref_img_lat = encode_vae(vae, ref_pt.unsqueeze(0).unsqueeze(2))[0]
    lat_h, lat_w = ref_img_lat.shape[-2:]
    ref_img_mask = get_i2v_mask(1, lat_h, lat_w, mask_len=1)
    reference_image_latents = np.concatenate([ref_img_mask, ref_img_lat], axis=0)

    t_load = time.time()
    cfg = json.load(open(os.path.join(hf_dir, "transformer/config.json")))
    mx.reset_peak_memory()
    transformer = WanAnimate2Transformer3DModel(cfg, bits=8, group_size=64, sparse_density=args.sparse_density)
    transformer.load_q8_dir(ckpt_dir)
    transformer.precompute_segment_context(prompt_embeds, img_clip)
    print(
        f"Loaded 40L MLX Q8 transformer in {time.time() - t_load:.2f}s "
        f"(peak Metal: {mx.get_peak_memory() / 1e9:.2f} GB)",
        flush=True,
    )

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(hf_dir, "scheduler"))
    rng = np.random.default_rng(args.seed)

    all_out = []
    out_frames_pt = None
    step0_d = args.step0_density if args.step0_density > 0.0 else args.sparse_density
    step_times = []

    if args.ckpt_dir:
        os.makedirs(os.path.expanduser(args.ckpt_dir), exist_ok=True)
    for k in range(num_segments):
        ckpt_file = os.path.join(os.path.expanduser(args.ckpt_dir), f"seg_{k:02d}.npy") if args.ckpt_dir else ""
        if ckpt_file and os.path.exists(ckpt_file):
            loaded = np.load(ckpt_file).astype(np.float32)
            out_frames_pt = torch.from_numpy(loaded).unsqueeze(0)
            seg_out = out_frames_pt[0] if k == 0 else out_frames_pt[0, :, prev_cond:]
            all_out.append(seg_out)
            print(f"[seg {k + 1}/{num_segments}] resumed from {ckpt_file} ({loaded.shape})", flush=True)
            continue
        t_seg = time.time()
        start = k * eff_seg
        seg_vid = vid_pt[:, start : start + seg_len].unsqueeze(0)
        mask_len = prev_cond if k > 0 else 0
        if mask_len > 0:
            prev_f = out_frames_pt[0, :, -mask_len:]
            cond_pix = torch.cat([prev_f, torch.zeros(3, seg_len - mask_len, height, width)], dim=1)
        else:
            cond_pix = torch.zeros(3, seg_len, height, width)
        if vae_mlx is not None:
            driving_lat = vae_mlx.encode_bcthw(seg_vid.numpy())[0]
            prev_lat = vae_mlx.encode_bcthw(cond_pix.unsqueeze(0).numpy())[0]
        else:
            driving_lat = encode_vae(vae, seg_vid)[0]
            prev_lat = encode_vae(vae, cond_pix.unsqueeze(0))[0]
            vae.to("cpu")
            torch.mps.empty_cache()
        driving_mask = get_i2v_mask(driving_lat.shape[1], lat_h, lat_w, mask_len=seg_len)
        driving_cond = np.concatenate([driving_mask, driving_lat], axis=0)
        prev_mask = get_i2v_mask(prev_lat.shape[1], lat_h, lat_w, mask_len=mask_len)
        prev_cond_lat = np.concatenate([prev_mask, prev_lat], axis=0)
        ref_latents = np.concatenate([reference_image_latents, prev_cond_lat], axis=1)
        print(f"[seg {k + 1}/{num_segments}] vae_encode ({args.vae_backend}) done in {time.time() - t_seg:.2f}s", flush=True)

        lat_t_ref = driving_lat.shape[1]
        ref_grid_size = (lat_t_ref, lat_h // 2, lat_w // 2)
        kv_cache = WanAnimate2KVCache(cfg["num_layers"])

        scheduler.set_timesteps(args.steps)
        timesteps = scheduler.timesteps.numpy()

        t_ext = time.time()
        _ = transformer(
            mx.array(driving_lat, dtype=mx.bfloat16),
            mx.array(driving_cond, dtype=mx.bfloat16),
            mx.array([float(timesteps[0])]),
            prompt_ref_embeds,
            cond_clip,
            kv_cache,
            "extract",
            ref_grid_size,
        )
        mx.eval(kv_cache.k, kv_cache.v)
        print(
            f"[seg {k + 1}/{num_segments}] extract: {time.time() - t_ext:.2f}s | "
            f"peak Metal: {mx.get_peak_memory() / 1e9:.2f} GB",
            flush=True,
        )

        latents_np = rng.standard_normal((16, ref_latents.shape[1], lat_h, lat_w)).astype(np.float32)
        ref_lat_mx = mx.array(ref_latents, dtype=mx.bfloat16)

        for step_i, t_val in enumerate(timesteps):
            dens = step0_d if step_i == 0 else args.sparse_density
            transformer.set_sparse_density(dens)
            t_s = time.time()
            noise_pred = transformer(
                mx.array(latents_np, dtype=mx.bfloat16),
                ref_lat_mx,
                mx.array([float(t_val)]),
                prompt_embeds,
                img_clip,
                kv_cache,
                "cached",
                ref_grid_size,
            )
            mx.eval(noise_pred)
            dt_step = time.time() - t_s
            step_times.append(dt_step)
            np_pred = np.array(noise_pred)
            latents_np = scheduler.step(
                torch.from_numpy(np_pred).unsqueeze(0),
                torch.tensor(t_val),
                torch.from_numpy(latents_np).unsqueeze(0),
                return_dict=False,
            )[0].squeeze(0).numpy()
            print(
                f"[seg {k + 1}/{num_segments}] step {step_i + 1}/{args.steps} "
                f"(t={t_val:.1f}, dens={dens:.2f}): {dt_step:.2f}s | "
                f"peak Metal: {mx.get_peak_memory() / 1e9:.2f} GB",
                flush=True,
            )

        kv_cache.clear()
        mx.clear_cache()

        t_dec = time.time()
        if vae_mlx is not None:
            out_frames_pt = torch.from_numpy(vae_mlx.decode_bcthw(latents_np[None, :, 1:]))
        else:
            vae.to(device)
            out_frames_pt = decode_vae(vae, latents_np[None, :, 1:])
        if ckpt_file:
            np.save(ckpt_file, out_frames_pt[0].numpy().astype(np.float16))
        seg_dt = time.time() - t_seg
        rem_eta = seg_dt * (num_segments - k - 1)
        print(
            f"[seg {k + 1}/{num_segments}] decode: {time.time() - t_dec:.2f}s | "
            f"seg total: {seg_dt:.2f}s | ETA: {rem_eta:.1f}s | "
            f"peak Metal: {mx.get_peak_memory() / 1e9:.2f} GB",
            flush=True,
        )

        seg_out = out_frames_pt[0] if k == 0 else out_frames_pt[0, :, prev_cond:]
        all_out.append(seg_out)

    keep_n = min(orig_n, sum(x.shape[1] for x in all_out))
    full = torch.cat(all_out, dim=1)[:, :keep_n]
    full_u8 = ((full.clamp(-1, 1) * 0.5 + 0.5) * 255.0).round().byte().permute(1, 2, 3, 0).numpy()

    out_path = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if args.no_audio:
        write_video_rgb(out_path, full_u8, fps=args.fps)
        muxed = False
    else:
        tmp_path = out_path + ".noaudio.mp4"
        write_video_rgb(tmp_path, full_u8, fps=args.fps)
        muxed = mux_audio(tmp_path, os.path.expanduser(args.video), out_path)

    peak_gb = mx.get_peak_memory() / 1e9
    med_step = float(np.median(step_times)) if step_times else 0.0
    print(
        f"DONE! Saved {out_path} ({keep_n} frames, audio={muxed}) in {time.time() - t_start:.1f}s | "
        f"median_step={med_step:.2f}s ({med_step * 25.0:.1f}ms/L) | peak_metal={peak_gb:.2f} GB",
        flush=True,
    )

    if args.psnr_ref:
        mean_p, min_p, max_p, n_cmp = compute_psnr(full_u8, os.path.expanduser(args.psnr_ref))
        print(
            f"PSNR vs {args.psnr_ref} ({n_cmp} frames): mean={mean_p:.2f} dB min={min_p:.2f} dB max={max_p:.2f} dB",
            flush=True,
        )


if __name__ == "__main__":
    main()

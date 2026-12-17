import os, json, time, math
import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import mlx.core as mx
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from transformers import CLIPVisionModel
from wan_animate2_mlx import WanAnimate2Transformer3DModel, WanAnimate2KVCache

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

def read_video_rgb(path):
    c = av.open(path)
    frames = []
    for f in c.decode(video=0):
        frames.append(f.to_ndarray(format='rgb24'))
    c.close()
    return np.stack(frames, axis=0)

def write_video_rgb(path, frames_u8, fps=16):
    c = av.open(path, mode='w')
    s = c.add_stream('libx264', rate=fps)
    s.width = frames_u8.shape[2]
    s.height = frames_u8.shape[1]
    s.pix_fmt = 'yuv420p'
    s.options = {'crf': '16', 'preset': 'medium'}
    for arr in frames_u8:
        vf = av.VideoFrame.from_ndarray(arr, format='rgb24')
        for pkt in s.encode(vf):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()

def letterbox_image(img, target_h, target_w):
    w, h = img.size
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img_r = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new('RGB', (target_w, target_h), (0, 0, 0))
    canvas.paste(img_r, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas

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
    t = F.interpolate(tensor_chw.unsqueeze(0), size=(224, 224), mode='bicubic', align_corners=False)
    t = t * 0.5 + 0.5
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    t = (t - mean) / std
    with torch.no_grad():
        out = clip_model(pixel_values=t.to(clip_model.device, clip_model.dtype), output_hidden_states=True)
    return out.hidden_states[-2].float().cpu().numpy()

def main():
    t_start = time.time()
    base = os.path.expanduser('~/wan-animate2-mlx')
    hf_dir = os.path.join(base, 'hf_model')
    ckpt_dir = os.path.join(base, 'ckpt_mlx_q8')
    video_path = os.path.expanduser('~/loxi-edit-port/test_inputs/steve_jobs_8s_hq.mp4')
    ref_path = os.path.expanduser('~/loxi-edit-port/test_inputs/vas_clean.png')
    out_path = os.path.join(base, 'out_wan22_animate2_sj.mp4')

    pe = np.load(os.path.join(base, 'prompt_embeds.npz'))
    prompt_embeds = mx.array(pe['prompt_embeds'][None, ...])
    prompt_ref_embeds = mx.array(pe['prompt_ref_embeds'][None, ...])

    frames = read_video_rgb(video_path)
    orig_n, height, width, _ = frames.shape
    print(f'Loaded driving video: {orig_n} frames, {width}x{height}', flush=True)

    seg_len = 81
    prev_cond = 1
    eff_seg = seg_len - prev_cond
    num_segments = max(1, math.ceil((orig_n - prev_cond) / eff_seg))
    needed = num_segments * eff_seg + prev_cond
    if orig_n < needed:
        pad_n = needed - orig_n
        rev = frames[-2::-1]
        pad = np.resize(rev, (pad_n, height, width, 3))
        frames_padded = np.concatenate([frames, pad], axis=0)
    else:
        frames_padded = frames[:needed]

    vid_pt = torch.from_numpy(frames_padded).permute(3, 0, 1, 2).float() / 127.5 - 1.0
    ref_img = letterbox_image(Image.open(ref_path).convert('RGB'), height, width)
    ref_pt = torch.from_numpy(np.array(ref_img)).permute(2, 0, 1).float() / 127.5 - 1.0

    device = torch.device('mps')
    print('Loading CLIP + VAE on MPS...', flush=True)
    clip = CLIPVisionModel.from_pretrained(os.path.join(hf_dir, 'image_encoder'), torch_dtype=torch.float16).to(device).eval()
    img_clip = mx.array(clip_encode(clip, ref_pt))
    cond_clip = mx.array(clip_encode(clip, vid_pt[:, 0]))
    del clip
    torch.mps.empty_cache()

    vae = AutoencoderKLWan.from_pretrained(os.path.join(hf_dir, 'vae'), torch_dtype=torch.float32).to(device).eval()
    ref_img_lat = encode_vae(vae, ref_pt.unsqueeze(0).unsqueeze(2))[0]
    lat_h, lat_w = ref_img_lat.shape[-2:]
    ref_img_mask = get_i2v_mask(1, lat_h, lat_w, mask_len=1)
    reference_image_latents = np.concatenate([ref_img_mask, ref_img_lat], axis=0)

    print('Loading MLX Q8 Wan2.2-Animate-2 14B transformer...', flush=True)
    t_load = time.time()
    cfg = json.load(open(os.path.join(hf_dir, 'transformer/config.json')))
    transformer = WanAnimate2Transformer3DModel(cfg, bits=8, group_size=64)
    transformer.load_q8_dir(ckpt_dir)
    print(f'Loaded MLX Q8 transformer in {time.time()-t_load:.2f}s (peak Metal: {mx.get_peak_memory()/1e9:.2f} GB)', flush=True)

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(hf_dir, 'scheduler'))
    num_steps = 4
    rng = np.random.default_rng(42)

    all_out = []
    out_frames_pt = None
    for k in range(num_segments):
        t_seg = time.time()
        start = k * eff_seg
        seg_vid = vid_pt[:, start : start + seg_len].unsqueeze(0)
        driving_lat = encode_vae(vae, seg_vid)[0]
        driving_mask = get_i2v_mask(driving_lat.shape[1], lat_h, lat_w, mask_len=seg_len)
        driving_cond = np.concatenate([driving_mask, driving_lat], axis=0)

        mask_len = prev_cond if k > 0 else 0
        if mask_len > 0:
            prev_f = out_frames_pt[0, :, -mask_len:]
            cond_pix = torch.cat([prev_f, torch.zeros(3, seg_len - mask_len, height, width)], dim=1)
        else:
            cond_pix = torch.zeros(3, seg_len, height, width)
        prev_lat = encode_vae(vae, cond_pix.unsqueeze(0))[0]
        prev_mask = get_i2v_mask(prev_lat.shape[1], lat_h, lat_w, mask_len=mask_len)
        prev_cond_lat = np.concatenate([prev_mask, prev_lat], axis=0)
        ref_latents = np.concatenate([reference_image_latents, prev_cond_lat], axis=1)

        lat_t_ref = driving_lat.shape[1]
        ref_grid_size = (lat_t_ref, lat_h // 2, lat_w // 2)
        kv_cache = WanAnimate2KVCache(cfg['num_layers'])

        scheduler.set_timesteps(num_steps)
        timesteps = scheduler.timesteps.numpy()

        t_ext = time.time()
        _ = transformer(
            mx.array(driving_lat, dtype=mx.bfloat16),
            mx.array(driving_cond, dtype=mx.bfloat16),
            mx.array([float(timesteps[0])]),
            prompt_ref_embeds,
            cond_clip,
            kv_cache,
            'extract',
            ref_grid_size,
        )
        mx.eval(kv_cache.k, kv_cache.v)
        print(f'[seg {k+1}/{num_segments}] extract: {time.time()-t_ext:.2f}s', flush=True)

        latents_np = rng.standard_normal((16, ref_latents.shape[1], lat_h, lat_w)).astype(np.float32)
        ref_lat_mx = mx.array(ref_latents, dtype=mx.bfloat16)

        for step_i, t_val in enumerate(timesteps):
            t_s = time.time()
            noise_pred = transformer(
                mx.array(latents_np, dtype=mx.bfloat16),
                ref_lat_mx,
                mx.array([float(t_val)]),
                prompt_embeds,
                img_clip,
                kv_cache,
                'cached',
                ref_grid_size,
            )
            mx.eval(noise_pred)
            np_pred = np.array(noise_pred)
            latents_np = scheduler.step(
                torch.from_numpy(np_pred).unsqueeze(0),
                torch.tensor(t_val),
                torch.from_numpy(latents_np).unsqueeze(0),
                return_dict=False,
            )[0].squeeze(0).numpy()
            print(f'[seg {k+1}/{num_segments}] step {step_i+1}/{num_steps} (t={t_val:.1f}): {time.time()-t_s:.2f}s', flush=True)

        kv_cache.clear()
        mx.clear_cache()

        t_dec = time.time()
        out_frames_pt = decode_vae(vae, latents_np[None, :, 1:])
        print(f'[seg {k+1}/{num_segments}] decode: {time.time()-t_dec:.2f}s | seg total: {time.time()-t_seg:.2f}s | peak Metal: {mx.get_peak_memory()/1e9:.2f} GB', flush=True)

        seg_out = out_frames_pt[0] if k == 0 else out_frames_pt[0, :, prev_cond:]
        all_out.append(seg_out)

    full = torch.cat(all_out, dim=1)[:, :orig_n]
    full_u8 = ((full.clamp(-1, 1) * 0.5 + 0.5) * 255.0).round().byte().permute(1, 2, 3, 0).numpy()
    write_video_rgb(out_path, full_u8, fps=16)
    print(f'DONE! Saved {out_path} ({orig_n} frames) in {time.time()-t_start:.1f}s total', flush=True)

if __name__ == '__main__':
    main()

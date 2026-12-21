import argparse
import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import importlib.util
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors_pt
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .deformation import _ARRAY_BUFFER, _pack_glb


def _load_bria_rmbg(model_id="briaai/RMBG-1.4"):
    import sys
    import types
    py_path = hf_hub_download(model_id, "briarmbg.py")
    cfg_path = hf_hub_download(model_id, "MyConfig.py")
    st_path = hf_hub_download(model_id, "model.safetensors")
    pkg = types.ModuleType("_bria_rmbg_pkg")
    pkg.__path__ = [os.path.dirname(py_path)]
    sys.modules["_bria_rmbg_pkg"] = pkg
    cfg_spec = importlib.util.spec_from_file_location("_bria_rmbg_pkg.MyConfig", cfg_path)
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules["_bria_rmbg_pkg.MyConfig"] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)
    spec = importlib.util.spec_from_file_location("_bria_rmbg_pkg.briarmbg", py_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_bria_rmbg_pkg.briarmbg"] = mod
    spec.loader.exec_module(mod)
    model = mod.BriaRMBG()
    state = load_safetensors_pt(st_path)
    model.load_state_dict(state, strict=True)
    return model


def _refine_mask(mask_u8, min_size=400):
    _, binary = cv2.threshold(mask_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_l <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    keep = np.zeros(num_l, dtype=bool)
    keep[largest] = True
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] >= max(min_size, int(areas.max() * 0.08)):
            keep[i] = True
    out = (keep[labels]).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    return out


def segment_frames_rmbg(frames_rgb, device="mps", model_id="briaai/RMBG-1.4"):
    dev = torch.device(device if (device == "mps" and torch.backends.mps.is_available()) else "cpu")
    model = _load_bria_rmbg(model_id).to(dev).eval()
    rgba_frames = []
    with torch.no_grad():
        for rgb in frames_rgb:
            h, w = rgb.shape[:2]
            inp = torch.from_numpy(rgb).float().permute(2, 0, 1)[None]
            inp = F.interpolate(inp, size=(1024, 1024), mode="bilinear", align_corners=False)
            inp = (inp / 255.0 - 0.5).to(dev)
            pred = model(inp)[0][0]
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            mask = _refine_mask((pred.cpu().numpy() * 255.0).astype(np.uint8))
            rgba = np.concatenate([rgb, mask[..., None]], axis=2)
            rgba_frames.append(Image.fromarray(rgba))
    del model
    return rgba_frames


def export_colored_glb(vertices, faces, colors_rgb):
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    cols = np.ascontiguousarray(np.clip(colors_rgb, 0.0, 1.0), dtype=np.float32)
    idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
    v_b = verts.tobytes()
    c_b = cols.tobytes()
    i_b = idx.tobytes()
    pv = -len(v_b) % 4
    pc = -len(c_b) % 4
    pi = -len(i_b) % 4
    off_c = len(v_b) + pv
    off_i = off_c + len(c_b) + pc
    binary = v_b + b"\x00" * pv + c_b + b"\x00" * pc + i_b + b"\x00" * pi
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_b), "target": _ARRAY_BUFFER},
            {"buffer": 0, "byteOffset": off_c, "byteLength": len(c_b), "target": _ARRAY_BUFFER},
            {"buffer": 0, "byteOffset": off_i, "byteLength": len(i_b), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(verts)),
                "type": "VEC3",
                "min": verts.min(axis=0).tolist(),
                "max": verts.max(axis=0).tolist(),
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(cols)),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": int(len(idx)),
                "type": "SCALAR",
            },
        ],
    }
    return _pack_glb(gltf, binary)


def build_solid_mesh_from_rgba(rgba_img, out_glb, grid_res=128, depth_model_id="depth-anything/Depth-Anything-V2-Small-hf"):
    rgba = np.asarray(rgba_img.convert("RGBA").resize((grid_res, grid_res), Image.Resampling.LANCZOS))
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    alpha = rgba[..., 3] > 127

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(depth_model_id)
    dmodel = AutoModelForDepthEstimation.from_pretrained(depth_model_id).to(dev).eval()
    on_w = (rgb * alpha[..., None] + (1.0 - alpha[..., None])).astype(np.float32)
    pil_in = Image.fromarray(np.clip(on_w * 255.0, 0, 255).astype(np.uint8))
    with torch.no_grad():
        inputs = proc(images=pil_in, return_tensors="pt").to(dev)
        pred = dmodel(**inputs).predicted_depth
        pred = F.interpolate(pred[:, None], size=(grid_res, grid_res), mode="bicubic", align_corners=False)[0, 0]
        depth = pred.cpu().numpy().astype(np.float32)
    del dmodel

    dist_in = cv2.distanceTransform(alpha.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    max_d = max(float(dist_in.max()), 1.0)
    inflate = np.sqrt(np.clip(dist_in / max_d, 0.0, 1.0)) * 0.24

    d_fg = depth[alpha]
    d_lo, d_hi = float(np.percentile(d_fg, 5)), float(np.percentile(d_fg, 95))
    d_norm = np.clip((depth - d_lo) / max(d_hi - d_lo, 1e-5), 0.0, 1.0)
    d_norm = cv2.GaussianBlur(d_norm, (5, 5), 1.2)

    z_front = inflate + (d_norm - 0.5) * 0.16 * np.clip(dist_in / (0.25 * max_d), 0.0, 1.0)
    z_back = -inflate * 0.92 + (d_norm - 0.5) * 0.06 * np.clip(dist_in / (0.25 * max_d), 0.0, 1.0)

    ys, xs = np.mgrid[0:grid_res, 0:grid_res]
    px = (xs.astype(np.float32) / float(grid_res - 1)) * 2.0 - 1.0
    py = 1.0 - (ys.astype(np.float32) / float(grid_res - 1)) * 2.0

    front_id = np.full((grid_res, grid_res), -1, dtype=np.int64)
    back_id = np.full((grid_res, grid_res), -1, dtype=np.int64)
    verts = []
    cols = []

    for r in range(grid_res):
        for c in range(grid_res):
            if not alpha[r, c]:
                continue
            front_id[r, c] = len(verts)
            verts.append([px[r, c], py[r, c], z_front[r, c]])
            cols.append(rgb[r, c])
            if dist_in[r, c] > 1.2:
                back_id[r, c] = len(verts)
                verts.append([px[r, c], py[r, c], z_back[r, c]])
                cols.append(rgb[r, c] * 0.85)
            else:
                back_id[r, c] = front_id[r, c]
                verts[front_id[r, c]][2] = 0.5 * (z_front[r, c] + z_back[r, c])

    faces = []
    for r in range(grid_res - 1):
        for c in range(grid_res - 1):
            a00, a01 = alpha[r, c], alpha[r, c + 1]
            a10, a11 = alpha[r + 1, c], alpha[r + 1, c + 1]
            if a00 and a01 and a10 and a11:
                f00, f01, f10, f11 = front_id[r, c], front_id[r, c + 1], front_id[r + 1, c], front_id[r + 1, c + 1]
                faces.append([f00, f10, f01])
                faces.append([f01, f10, f11])
                b00, b01, b10, b11 = back_id[r, c], back_id[r, c + 1], back_id[r + 1, c], back_id[r + 1, c + 1]
                if len({b00, b01, b10}) == 3:
                    faces.append([b00, b01, b10])
                if len({b01, b11, b10}) == 3:
                    faces.append([b01, b11, b10])

    verts_arr = np.asarray(verts, dtype=np.float32)
    cols_arr = np.asarray(cols, dtype=np.float32)
    faces_arr = np.asarray(faces, dtype=np.int64)

    lo = verts_arr.min(axis=0)
    hi = verts_arr.max(axis=0)
    center = 0.5 * (lo + hi)
    scale = 1.9 / max(float((hi - lo).max()), 1e-6)
    verts_arr = (verts_arr - center) * scale

    glb_bytes = export_colored_glb(verts_arr, faces_arr, cols_arr)
    os.makedirs(os.path.dirname(os.path.abspath(out_glb)), exist_ok=True)
    with open(out_glb, "wb") as f:
        f.write(glb_bytes)
    return len(verts_arr), len(faces_arr)


def main():
    ap = argparse.ArgumentParser(description="Segment video clip and build watertight 3D GLB mesh from frame 0")
    ap.add_argument("--video", type=str, required=True)
    ap.add_argument("--out_frames_dir", type=str, required=True)
    ap.add_argument("--out_glb", type=str, required=True)
    ap.add_argument("--start_sec", type=float, default=2.6)
    ap.add_argument("--num_frames", type=int, default=48)
    ap.add_argument("--crop_y0", type=int, default=120)
    ap.add_argument("--crop_y1", type=int, default=1020)
    ap.add_argument("--grid_res", type=int, default=128)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_idx = int(round(args.start_sec * fps))
    raw_rgb = []
    idx = 0
    while len(raw_rgb) < args.num_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx >= start_idx:
            crop = bgr[args.crop_y0 : args.crop_y1, :]
            raw_rgb.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()

    rgba_frames = segment_frames_rmbg(raw_rgb)
    os.makedirs(args.out_frames_dir, exist_ok=True)
    for i, img in enumerate(rgba_frames):
        img.save(os.path.join(args.out_frames_dir, f"frame_{i:03d}.png"))

    boxes = [f.getchannel("A").getbbox() for f in rgba_frames if f.getchannel("A").getbbox() is not None]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    side = max(x1 - x0, y1 - y0)
    pad_x = int(side * 0.1) + (side - (x1 - x0)) // 2
    pad_y = int(side * 0.1) + (side - (y1 - y0)) // 2
    arr0 = np.asarray(rgba_frames[0])[y0:y1, x0:x1]
    sq0 = Image.fromarray(np.pad(arr0, ((pad_y, pad_y), (pad_x, pad_x), (0, 0))))

    nv, nf = build_solid_mesh_from_rgba(sq0, args.out_glb, grid_res=args.grid_res)
    print(f"PREPARED {len(rgba_frames)} RGBA frames in {args.out_frames_dir} and 3D mesh {args.out_glb} ({nv} verts, {nf} faces)")


if __name__ == "__main__":
    main()

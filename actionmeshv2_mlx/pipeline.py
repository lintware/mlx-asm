import json
import os
import re
import time
from dataclasses import dataclass, field
import cv2
import numpy as np
from PIL import Image
import mlx.core as mx

from .deformation import (
    MeshDeformation,
    SimpleMesh,
    export_simple_glb,
    load_mesh_file,
    sample_mesh_surface,
    skin_glb,
    weld,
)
from .models import (
    Coupler,
    Decoupler,
    Dinov2Encoder,
    FlowSampler,
    MotionDiffusionModel,
    POSITION_SCALE,
    TripoSGVAEEncoder,
)
from .nodes import (
    farthest_point_sampling_np,
    fit_to_box,
    pack_nodes,
    rigid_copies,
    select_nodes,
    smooth_positions,
    transform_points,
    unpack_nodes,
)

FRAME_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
DINO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DINO_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_dtype(name):
    if name == "bfloat16":
        return mx.bfloat16
    if name == "float16":
        return mx.float16
    if name == "float32":
        return mx.float32
    raise ValueError(f"unsupported dtype: {name}")


def _natural_key(name):
    parts = re.split(r"(\d+)", name)
    return [int(p) if i % 2 else p for i, p in enumerate(parts)], name


def load_frames(path, start_frame=0, stride=1, max_frames=None):
    if os.path.isdir(path):
        names = sorted(
            (n for n in os.listdir(path) if n.lower().endswith(FRAME_EXTENSIONS) and not n.startswith(".")),
            key=_natural_key,
        )
        names = names[start_frame::stride][:max_frames]
        frames = [Image.open(os.path.join(path, n)).convert("RGBA") for n in names]
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        frames = []
        idx = 0
        while max_frames is None or len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx >= start_frame and (idx - start_frame) % stride == 0:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)))
            idx += 1
        cap.release()
    if not frames:
        raise ValueError(f"no frames loaded from {path}")
    return frames


def video_fps(path):
    if os.path.isdir(path):
        return 24.0
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 24.0


def on_white(frame):
    rgba = np.asarray(frame.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = rgba[..., 3:4]
    rgb = rgba[..., :3] * alpha + (1.0 - alpha)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))


def crop_frames_square(frames, padding=0.1):
    boxes = []
    for f in frames:
        a = np.asarray(f.getchannel("A"))
        if np.any(a < 250) and np.any(a > 127):
            b = f.getchannel("A").getbbox()
            if b is not None:
                boxes.append(b)
    if len(boxes) == len(frames):
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
        y1 = max(b[3] for b in boxes)
        side = max(x1 - x0, y1 - y0)
        pad_x = int(side * padding) + (side - (x1 - x0)) // 2
        pad_y = int(side * padding) + (side - (y1 - y0)) // 2
        out = []
        for f in frames:
            arr = np.asarray(f.convert("RGBA"))[y0:y1, x0:x1]
            padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)))
            out.append(Image.fromarray(padded))
        return out
    out = []
    for f in frames:
        w, h = f.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        out.append(f.crop((left, top, left + side, top + side)))
    return out


def preprocess_dinov2_batch(frames):
    imgs = []
    for frame in frames:
        rgb = on_white(frame)
        w, h = rgb.size
        if w <= h:
            nw = 256
            nh = int(round(256.0 * h / float(w)))
        else:
            nh = 256
            nw = int(round(256.0 * w / float(h)))
        resized = rgb.resize((nw, nh), resample=Image.Resampling.BICUBIC)
        left = (nw - 224) // 2
        top = (nh - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        arr = (arr - DINO_MEAN) / DINO_STD
        imgs.append(arr)
    return mx.array(np.stack(imgs, axis=0), dtype=mx.float32)


def _window_slices(num_frames, window_size):
    windows = []
    start = 0
    while True:
        end = min(start + window_size, num_frames)
        windows.append(slice(max(0, end - window_size), end))
        if end == num_frames:
            return windows
        start = end - 1


@dataclass
class ActionMeshV2Config:
    num_nodes: int = 128
    max_node_candidates: int = 20480
    video_batch_size: int = 16
    window_size: int = 16
    num_steps: int = 15
    shift: float = 3.0
    guidance_scale: float = 1.4
    box_extent: float = 0.95
    num_surface_points: int = 20480
    num_rigid_copies: int = 12
    smoothing: float = 0.5
    weld_tolerance: float = 1e-3
    dtype: str = "float16"
    quant_bits: int | None = None
    use_metal: bool = True
    use_kv_cache: bool = True
    use_uncond_bypass: bool = True
    seed: int = 42
    deformation: MeshDeformation = field(default_factory=MeshDeformation)


@dataclass
class MeshAnimationResult:
    mesh: SimpleMesh
    vertices: np.ndarray
    node_positions: np.ndarray
    node_rotations: np.ndarray
    node_indices: np.ndarray
    identity: np.ndarray
    skinning: object
    timings: dict

    def save(self, output_dir, fps=24.0):
        os.makedirs(output_dir, exist_ok=True)
        np.savez(
            os.path.join(output_dir, "nodes.npz"),
            positions=self.node_positions,
            rotations=self.node_rotations,
            indices=self.node_indices,
        )
        src_glb = self.mesh.source_glb or export_simple_glb(self.mesh.vertices, self.mesh.faces)
        glb_bytes = skin_glb(src_glb, self.skinning, fps=fps)
        with open(os.path.join(output_dir, "animated.glb"), "wb") as f:
            f.write(glb_bytes)


class ActionMeshV2MLX:
    def __init__(self, weights_dir, dinov2_dir, triposg_vae_dir, config=None):
        self.weights_dir = weights_dir
        self.dinov2_dir = dinov2_dir
        self.triposg_vae_dir = triposg_vae_dir
        self.config = config or ActionMeshV2Config()
        self.compute_dtype = resolve_dtype(self.config.dtype)
        self.sampler = FlowSampler(
            self.config.num_steps, self.config.shift, self.config.guidance_scale
        )
        self.motion_model = None
        self.decoupler = None
        self.coupler = None
        self.dinov2 = None
        self.triposg_vae = None

    def load_models(self, load_coupler=False):
        t0 = time.perf_counter()
        manifest_path = os.path.join(self.weights_dir, "mlx_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            qbits = manifest.get("quant_bits")
            self.motion_model = MotionDiffusionModel.from_mlx_safetensors(
                os.path.join(self.weights_dir, "motion_diffusion_model", "config.json"),
                os.path.join(self.weights_dir, "motion_diffusion_model", "model.safetensors"),
                quant_bits=qbits,
                fused_qkv=manifest.get("fuse_qkv", True),
            )
            self.decoupler = Decoupler.from_mlx_safetensors(
                os.path.join(self.weights_dir, "mesh", "decoupler", "config.json"),
                os.path.join(self.weights_dir, "mesh", "decoupler", "model.safetensors"),
                quant_bits=qbits,
            )
            if load_coupler:
                self.coupler = Coupler.from_mlx_safetensors(
                    os.path.join(self.weights_dir, "mesh", "coupler", "config.json"),
                    os.path.join(self.weights_dir, "mesh", "coupler", "model.safetensors"),
                    quant_bits=qbits,
                )
        else:
            self.motion_model = MotionDiffusionModel.from_raw_safetensors(
                os.path.join(self.weights_dir, "motion_diffusion_model"),
                compute_dtype=self.compute_dtype,
                fuse_qkv=True,
                quant_bits=self.config.quant_bits,
            )
            self.decoupler = Decoupler.from_raw_safetensors(
                os.path.join(self.weights_dir, "mesh", "decoupler"),
                compute_dtype=self.compute_dtype,
                quant_bits=self.config.quant_bits,
            )
            if load_coupler:
                self.coupler = Coupler.from_raw_safetensors(
                    os.path.join(self.weights_dir, "mesh", "coupler"),
                    compute_dtype=self.compute_dtype,
                    quant_bits=self.config.quant_bits,
                )
        self.dinov2 = Dinov2Encoder.from_pretrained(self.dinov2_dir, compute_dtype=self.compute_dtype)
        self.triposg_vae = TripoSGVAEEncoder.from_pretrained(self.triposg_vae_dir, compute_dtype=mx.float32)
        return time.perf_counter() - t0

    def encode_video(self, frames):
        feats = []
        bs = self.config.video_batch_size
        for s in range(0, len(frames), bs):
            batch = preprocess_dinov2_batch(frames[s : s + bs])
            h = self.dinov2(batch, compute_dtype=self.compute_dtype, use_metal=self.config.use_metal)
            mx.eval(h)
            feats.append(h)
        return mx.concatenate(feats, axis=0)[None]

    def extract_identity(self, mesh, node_positions):
        cfg = self.config
        surface = sample_mesh_surface(mesh, cfg.num_surface_points, cfg.seed)
        surfaces, positions, rotations = rigid_copies(
            surface, node_positions, cfg.num_rigid_copies, (1.0, 1.0), cfg.seed
        )
        num_tokens = 2048
        num_pts = surfaces.shape[1]
        presampled = np.random.default_rng(cfg.seed).choice(
            num_pts, 4 * num_tokens, replace=4 * num_tokens > num_pts
        )
        q_idx = farthest_point_sampling_np(surfaces[:1, presampled, :3], num_tokens)
        q_idx = presampled[q_idx]
        q_idx = np.repeat(q_idx, cfg.num_rigid_copies, axis=0)
        queries = np.take_along_axis(surfaces, q_idx[..., None], axis=1)

        latents_list = []
        chunk = 4
        for s in range(0, cfg.num_rigid_copies, chunk):
            q_mx = mx.array(queries[s : s + chunk], dtype=mx.float32)
            s_mx = mx.array(surfaces[s : s + chunk], dtype=mx.float32)
            lat = self.triposg_vae(q_mx, s_mx, compute_dtype=mx.float32, use_metal=cfg.use_metal)
            mx.eval(lat)
            latents_list.append(lat)
        latents = mx.concatenate(latents_list, axis=0)

        rot_exp = np.broadcast_to(rotations[:, None, :, :], (cfg.num_rigid_copies, positions.shape[1], 3, 3))
        packed = pack_nodes(mx.array(positions, dtype=mx.float32), mx.array(rot_exp, dtype=mx.float32))

        id_list = []
        for s in range(0, cfg.num_rigid_copies, chunk):
            out = self.decoupler(
                latents[s : s + chunk],
                packed[s : s + chunk],
                compute_dtype=self.compute_dtype,
                use_metal=cfg.use_metal,
            )
            mx.eval(out)
            id_list.append(out)
        identities = mx.concatenate(id_list, axis=0)
        identity = self.decoupler.normalize(mx.mean(identities, axis=0))
        mx.eval(identity)
        return identity

    def generate_poses(self, video_features, identity, nodes_ref, representation="mesh"):
        cfg = self.config
        num_frames = video_features.shape[1]
        k = nodes_ref.shape[0]
        nodes_ref_mx = mx.array(nodes_ref, dtype=mx.float32)
        eye = mx.broadcast_to(mx.eye(3, dtype=mx.float32)[None, :, :], (k, 3, 3))
        packed_ref = pack_nodes(nodes_ref_mx / POSITION_SCALE, eye)

        nodes = np.zeros((num_frames, k, 9), dtype=np.float32)
        nodes[0] = np.asarray(packed_ref, dtype=np.float32)
        done = 1

        cached_id_kv = None
        if cfg.use_kv_cache:
            cached_id_kv = self.motion_model.precompute_identity_kv(
                identity[None],
                representation,
                compute_dtype=self.compute_dtype,
                use_metal=cfg.use_metal,
            )
            mx.eval(cached_id_kv)

        windows = _window_slices(num_frames, cfg.window_size)
        for w, window in enumerate(windows):
            given = done - window.start
            frame_index = mx.arange(window.start, window.stop, dtype=mx.int32)[None]
            vid_win = video_features[:, window, :, :]

            cached_vid_kv = None
            uncond_bypass = False
            if cfg.use_kv_cache:
                cached_vid_kv = self.motion_model.precompute_video_kv(
                    vid_win,
                    compute_dtype=self.compute_dtype,
                    use_metal=cfg.use_metal,
                )
                mx.eval(cached_vid_kv)
                uncond_bypass = cfg.use_uncond_bypass

            if not uncond_bypass:
                vid_cfg = mx.concatenate([mx.zeros_like(vid_win), vid_win], axis=0)
            else:
                vid_cfg = None

            idx_arr = np.arange(cfg.window_size)
            known = mx.array((idx_arr == 0)[None])
            pinned = mx.array(((idx_arr > 0) & (idx_arr < given))[None])
            known_vals = mx.array(nodes[window][None], dtype=mx.float32)

            rng = np.random.default_rng(cfg.seed + w)
            noise = mx.array(rng.standard_normal((1, cfg.window_size, k, 9)).astype(np.float32))

            id_in = identity[None]
            ref_in = packed_ref[None]

            cached_rope = self.motion_model.precompute_rope(frame_index, k, b=2)
            mx.eval(cached_rope)

            def velocity_fn(x_cfg, flow_step_cfg):
                n_b = x_cfg.shape[0]
                return self.motion_model(
                    x_cfg,
                    flow_step_cfg,
                    mx.broadcast_to(frame_index, (n_b, cfg.window_size)),
                    vid_cfg,
                    mx.broadcast_to(id_in, (n_b, id_in.shape[1], id_in.shape[2])),
                    mx.broadcast_to(ref_in, (n_b, k, 9)),
                    representation,
                    compute_dtype=self.compute_dtype,
                    use_metal=cfg.use_metal,
                    cached_video_kv=cached_vid_kv if uncond_bypass else None,
                    cached_identity_kv=cached_id_kv,
                    uncond_zero_half=uncond_bypass,
                    cached_rope=cached_rope if n_b == 2 else None,
                )

            sample = self.sampler.sample(velocity_fn, noise, known, known_vals, pinned)[0]
            new_pos, new_rot = unpack_nodes(sample[given:])
            new_packed = pack_nodes(new_pos, new_rot)
            mx.eval(new_packed)
            nodes[done : window.stop] = np.asarray(new_packed, dtype=np.float32)
            done = window.stop

        pos_mx, rot_mx = unpack_nodes(mx.array(nodes, dtype=mx.float32))
        mx.eval(pos_mx, rot_mx)
        return np.asarray(pos_mx * POSITION_SCALE, dtype=np.float32), np.asarray(rot_mx, dtype=np.float32)

    def animate_mesh(self, frames, mesh_path):
        timings = {}
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        asset = load_mesh_file(mesh_path)
        welded = weld(asset, self.config.weld_tolerance)
        model_from_asset = fit_to_box(welded.mesh.vertices, self.config.box_extent)
        ref_mesh = welded.mesh.copy()
        ref_mesh.vertices = transform_points(ref_mesh.vertices, model_from_asset).astype(np.float32)
        node_indices = select_nodes(
            ref_mesh.vertices, self.config.num_nodes, self.config.max_node_candidates, self.config.seed
        )
        nodes_ref = ref_mesh.vertices[node_indices]
        timings["mesh_prep_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        identity = self.extract_identity(ref_mesh, nodes_ref)
        timings["factorize_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        video_features = self.encode_video(frames)
        timings["dinov2_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        positions, rotations = self.generate_poses(video_features, identity, nodes_ref, representation="mesh")
        positions = smooth_positions(positions, self.config.smoothing)
        timings["motion_diffusion_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        asset_from_model = np.linalg.inv(model_from_asset)
        rot_scale = float(np.linalg.norm(asset_from_model[:3, 0]))
        rot_mat = asset_from_model[:3, :3] / rot_scale
        asset_node_pos = transform_points(positions, asset_from_model).astype(np.float32)
        asset_node_rot = (rot_mat @ rotations.astype(np.float64) @ rot_mat.T).astype(np.float32)

        solved = self.config.deformation.solve(
            ref_mesh.vertices, welded.edges(), node_indices, positions, rotations
        )
        solved = solved.for_vertices(welded.vertex_map)
        skinning = solved.transformed(asset_from_model)
        vertices_seq = skinning.deform_metal(asset.vertices)
        timings["deform_s"] = time.perf_counter() - t0
        timings["total_s"] = time.perf_counter() - t_total

        return MeshAnimationResult(
            mesh=asset,
            vertices=vertices_seq,
            node_positions=asset_node_pos,
            node_rotations=asset_node_rot,
            node_indices=welded.representatives[node_indices],
            identity=np.asarray(identity, dtype=np.float32),
            skinning=skinning,
            timings=timings,
        )

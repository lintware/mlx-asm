import math
import subprocess
import numpy as np
import mlx.core as mx
import cv2

from .metal_kernels import metal_rasterize_mesh

MINT_CLAY = np.array([76.0 / 255.0, 156.0 / 255.0, 128.0 / 255.0], dtype=np.float32)
GOLD_NODE = (60, 210, 255)


def compute_vertex_normals(vertices, faces):
    v = vertices.astype(np.float32)
    f = faces.astype(np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    nlen = np.linalg.norm(vn, axis=-1, keepdims=True)
    return np.where(nlen > 1e-12, vn / np.maximum(nlen, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))


def fit_camera_np(points, azimuth_deg=0.0, elevation_deg=10.0, fov_deg=40.0, margin=1.15):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    view = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], dtype=np.float32)
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_world, view)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(view, right)
    x = pts @ right
    y = pts @ up
    z = pts @ view
    mid_x = 0.5 * (x.max() + x.min())
    mid_y = 0.5 * (y.max() + y.min())
    mid_z = 0.5 * (z.max() + z.min())
    target = mid_x * right + mid_y * up + mid_z * view
    lateral = np.maximum(np.abs(x - mid_x), np.abs(y - mid_y))
    tan_half = math.tan(math.radians(fov_deg * 0.5))
    dist = float(np.max(z - mid_z + lateral * margin / tan_half))
    return target.astype(np.float32), max(dist, 0.5), view, right, up


def project_points(pts, target, dist, view, right, up, width, height, fov_deg=40.0):
    eye = target + dist * view
    rel = pts - eye[None, :]
    cx = rel @ right
    cy = rel @ up
    cz = -(rel @ view)
    f = (0.5 * min(width, height)) / math.tan(math.radians(fov_deg * 0.5))
    sx = (cx / np.maximum(cz, 1e-5)) * f + 0.5 * width
    sy = (-cy / np.maximum(cz, 1e-5)) * f + 0.5 * height
    return np.stack([sx, sy, cz], axis=-1).astype(np.float32)


def render_mesh_sequence_metal(
    vertices_seq,
    faces,
    width=512,
    height=512,
    azimuth_deg=0.0,
    elevation_deg=10.0,
    orbit_deg=0.0,
    fov_deg=40.0,
    vertex_colors=None,
    bg_rgb=(18, 22, 28),
    node_positions=None,
):
    t_len = len(vertices_seq)
    v_count = vertices_seq.shape[1]
    if vertex_colors is None:
        vcols = np.broadcast_to(MINT_CLAY[None, :], (v_count, 3)).copy()
    else:
        vcols = np.asarray(vertex_colors, dtype=np.float32)
    vcols_mx = mx.array(vcols, dtype=mx.float32)
    faces_mx = mx.array(faces.astype(np.uint32), dtype=mx.uint32)
    bg = np.asarray(bg_rgb, dtype=np.float32) / 255.0

    target, dist, _, _, _ = fit_camera_np(
        vertices_seq, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg, fov_deg=fov_deg
    )
    frames_out = []
    for t in range(t_len):
        az = azimuth_deg + (orbit_deg * float(t) / max(t_len - 1, 1))
        az_r = math.radians(az)
        el_r = math.radians(elevation_deg)
        view = np.array([math.cos(el_r) * math.sin(az_r), math.sin(el_r), math.cos(el_r) * math.cos(az_r)], dtype=np.float32)
        right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), view)
        right = right / max(float(np.linalg.norm(right)), 1e-8)
        up = np.cross(view, right)

        verts = vertices_seq[t].astype(np.float32)
        screen = project_points(verts, target, dist, view, right, up, width, height, fov_deg)
        normals = compute_vertex_normals(verts, faces)

        lkey = view + np.array([0.0, 0.8, 0.0], dtype=np.float32) - 0.5 * right
        lfill = view - np.array([0.0, 0.3, 0.0], dtype=np.float32) + 0.9 * right
        light_params = mx.array(np.concatenate([lkey, lfill, view]).astype(np.float32))

        rgba = metal_rasterize_mesh(
            mx.array(screen, dtype=mx.float32),
            faces_mx,
            mx.array(normals, dtype=mx.float32),
            vcols_mx,
            width,
            height,
            light_params,
        )
        mx.eval(rgba)
        arr = np.asarray(rgba, dtype=np.float32)
        alpha = arr[..., 3:4]
        rgb = arr[..., :3] * alpha + bg[None, None, :] * (1.0 - alpha)
        frame_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

        if node_positions is not None:
            n_scr = project_points(node_positions[t].astype(np.float32), target, dist, view, right, up, width, height, fov_deg)
            for nx, ny, nz in n_scr:
                if nz > 0 and 0 <= nx < width and 0 <= ny < height:
                    cv2.circle(frame_u8, (int(round(nx)), int(round(ny))), 2, (255, 195, 70), -1, lineType=cv2.LINE_AA)
        frames_out.append(frame_u8)
    return frames_out


def compose_showcase_mp4(
    input_frames_rgb,
    mesh_front_frames,
    mesh_orbit_frames,
    output_mp4,
    fps=24.0,
    title="ActionMeshV2 Native Apple Silicon (mlx-asm)",
    subtitle="",
):
    n = min(len(input_frames_rgb), len(mesh_front_frames), len(mesh_orbit_frames))
    panel = mesh_front_frames[0].shape[0]
    header_h = 64
    footer_h = 44
    total_w = panel * 3
    total_h = header_h + panel + footer_h

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{total_w}x{total_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    labels = ["INPUT VIDEO", "4D MESH (FRONT + 128 NODES)", "4D MESH (ORBIT VIEW)"]
    for i in range(n):
        canvas = np.full((total_h, total_w, 3), (14, 17, 22), dtype=np.uint8)
        inp = cv2.resize(input_frames_rgb[i], (panel, panel), interpolation=cv2.INTER_AREA)
        canvas[header_h : header_h + panel, 0:panel] = inp
        canvas[header_h : header_h + panel, panel : 2 * panel] = mesh_front_frames[i]
        canvas[header_h : header_h + panel, 2 * panel : 3 * panel] = mesh_orbit_frames[i]

        cv2.line(canvas, (panel, header_h), (panel, header_h + panel), (45, 55, 70), 2)
        cv2.line(canvas, (2 * panel, header_h), (2 * panel, header_h + panel), (45, 55, 70), 2)

        cv2.putText(canvas, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 245, 250), 2, cv2.LINE_AA)
        if subtitle:
            cv2.putText(canvas, subtitle, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 220, 185), 1, cv2.LINE_AA)

        for idx, lbl in enumerate(labels):
            x0 = idx * panel + 14
            y0 = header_h + panel + 28
            cv2.putText(canvas, lbl, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 200, 215), 1, cv2.LINE_AA)
        frame_txt = f"FRAME {i + 1:02d}/{n:02d}"
        cv2.putText(canvas, frame_txt, (total_w - 145, header_h + panel + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 220, 185), 1, cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")
    return output_mp4

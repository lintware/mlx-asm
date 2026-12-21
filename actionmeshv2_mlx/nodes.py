import math
import numpy as np
import mlx.core as mx


def pack_nodes(positions, rotations):
    rotations_6d = rotations.astype(positions.dtype)[..., :2, :].reshape(*rotations.shape[:-2], 6)
    return mx.concatenate([positions, rotations_6d], axis=-1)


def _normalize_last(x, eps=1e-12):
    norm = mx.sqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), eps * eps))
    return x / norm


def _cross_last(a, b):
    x = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    y = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    z = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return mx.stack([x, y, z], axis=-1)


def unpack_nodes(packed):
    row1 = packed[..., 3:6]
    row2 = packed[..., 6:9]
    b1 = _normalize_last(row1)
    proj = mx.sum(b1 * row2, axis=-1, keepdims=True) * b1
    b2 = _normalize_last(row2 - proj)
    b3 = _cross_last(b1, b2)
    return packed[..., :3], mx.stack([b1, b2, b3], axis=-2)


def farthest_point_sampling_np(points, num_samples):
    pts = np.asarray(points, dtype=np.float32)
    b, n, _ = pts.shape
    indices = np.zeros((b, num_samples), dtype=np.int64)
    sq_dist = np.full((b, n), np.inf, dtype=np.float32)
    batch_idx = np.arange(b)
    for i in range(1, num_samples):
        ref = pts[batch_idx, indices[:, i - 1]][:, None, :]
        diff = pts - ref
        d2 = np.sum(diff * diff, axis=-1)
        sq_dist = np.minimum(sq_dist, d2)
        indices[:, i] = np.argmax(sq_dist, axis=1)
    return indices


def select_nodes(points, num_nodes, max_candidates, seed):
    pts = np.asarray(points, dtype=np.float32)
    n = pts.shape[0]
    candidates = np.arange(n, dtype=np.int64)
    if n > max_candidates:
        rng = np.random.default_rng(seed)
        candidates = rng.permutation(n)[:max_candidates]
    idx = farthest_point_sampling_np(pts[candidates][None], num_nodes)[0]
    return candidates[idx]


def smooth_positions(positions, smoothing):
    pos = np.asarray(positions, dtype=np.float32)
    num_frames = pos.shape[0]
    if smoothing == 0 or num_frames < 2:
        return pos.copy()
    sigma = math.sqrt(2.0 * smoothing)
    radius = min(math.ceil(3.0 * sigma), num_frames - 1)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    kernel = kernel / np.sum(kernel)
    padded = np.pad(pos, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(pos)
    for k_idx, w in enumerate(kernel):
        out += w * padded[k_idx : k_idx + num_frames]
    out[0] = pos[0]
    return out


def fit_to_box(points, extent):
    pts = np.asarray(points, dtype=np.float64)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = (lo + hi) * 0.5
    scale = float(extent / np.max((hi - lo + 1e-6) * 0.5))
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = -scale * center
    return matrix


def transform_points(points, matrix):
    pts = np.asarray(points, dtype=np.float64)
    mat = np.asarray(matrix, dtype=np.float64)
    return pts @ mat[:3, :3].T + mat[:3, 3]


def _fill_box_np(xyz, extent):
    lo = xyz.min(axis=1, keepdims=True)
    hi = xyz.max(axis=1, keepdims=True)
    scale = extent / np.max((hi - lo + 1e-6) * 0.5, axis=-1, keepdims=True)
    return (xyz - (lo + hi) * 0.5) * scale


def _fit_box_np(xyz, extent):
    max_abs = np.max(np.abs(xyz), axis=(1, 2), keepdims=True)
    return xyz * np.minimum(extent / np.maximum(max_abs, 1e-6), 1.0)


def _max_translation_np(xyz, direction, extent):
    xyz_max = xyz.max(axis=1)
    xyz_min = xyz.min(axis=1)
    pos_lim = (extent - xyz_max) / np.maximum(direction, 1e-8)
    neg_lim = (-extent - xyz_min) / np.minimum(direction, -1e-8)
    limit = np.where(direction > 0.0, pos_lim, neg_lim)
    return np.maximum(np.min(limit, axis=1, keepdims=True), 0.0)


def _axis_rotation_np(axis, degrees):
    angle = degrees / 180.0 * math.pi
    c = np.cos(angle)
    s = np.sin(angle)
    one = np.ones_like(angle)
    zero = np.zeros_like(angle)
    if axis == "X":
        rows = (one, zero, zero, zero, c, -s, zero, s, c)
    elif axis == "Y":
        rows = (c, zero, s, zero, one, zero, -s, zero, c)
    else:
        rows = (c, -s, zero, s, c, zero, zero, zero, one)
    return np.stack(rows, axis=-1).reshape(*angle.shape, 3, 3)


def rigid_copies(
    surface,
    node_positions,
    num_copies,
    copy_scale_range,
    seed,
    extent=0.99,
    max_angles=(180.0, 30.0, 30.0),
    scale_range=(0.6, 1.0),
    max_translation=0.3,
):
    surf = np.asarray(surface, dtype=np.float32)
    nodes = np.asarray(node_positions, dtype=np.float32)
    num_points = surf.shape[0]

    def rand(*shape):
        return np.random.default_rng(seed).random(shape).astype(np.float32)

    xyz_single = np.concatenate([surf[:, :3], nodes], axis=0)
    xyz = np.repeat(xyz_single[None], num_copies, axis=0)
    normals = np.repeat(surf[None, :, 3:6], num_copies, axis=0)
    xyz_0 = xyz[:1].copy()
    normals_0 = normals[:1].copy()

    angles = rand(num_copies, 3) * 2.0 - 1.0
    rotations = np.repeat(np.eye(3, dtype=np.float32)[None], num_copies, axis=0)
    for i, (axis, max_angle) in enumerate(zip("YXZ", max_angles)):
        rotations = _axis_rotation_np(axis, angles[:, i] * max_angle) @ rotations
    xyz = _fill_box_np(xyz @ np.swapaxes(rotations, -1, -2), extent)
    normals = normals @ np.swapaxes(rotations, -1, -2)

    scale = rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    xyz = xyz * np.minimum(scale, 1.0)

    if copy_scale_range != (1.0, 1.0):
        low, high = copy_scale_range
        copy_scale = rand(num_copies, 1) * (high - low) + low
        max_scale = extent / np.maximum(np.max(np.abs(xyz), axis=(1, 2))[:, None], 1e-6)
        xyz = xyz * np.minimum(copy_scale, max_scale)[:, None]

    randoms = rand(num_copies, 4)
    direction = randoms[:, :3] * 2.0 - 1.0
    norm = np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
    direction = direction / norm
    radius = np.minimum(
        randoms[:, 3:] * max_translation,
        _max_translation_np(xyz, direction, extent),
    )
    xyz = xyz + direction[:, None] * radius[:, None]

    xyz = np.concatenate([_fit_box_np(xyz_0, extent), _fit_box_np(xyz, extent)[1:]], axis=0)
    normals = np.concatenate([normals_0, normals[1:]], axis=0)
    rotations = np.concatenate([np.eye(3, dtype=np.float32)[None], rotations[1:]], axis=0)

    if surf.shape[1] > 6:
        features = np.repeat(surf[None, :, 6:], num_copies, axis=0)
        surfaces = np.concatenate([xyz[:, :num_points], normals, features], axis=-1)
    else:
        surfaces = np.concatenate([xyz[:, :num_points], normals], axis=-1)
    return surfaces.astype(np.float32), xyz[:, num_points:].astype(np.float32), rotations.astype(np.float32)

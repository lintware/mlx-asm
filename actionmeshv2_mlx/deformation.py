import dataclasses
import functools
import json
import os
import struct
from dataclasses import dataclass
import numpy as np
import mlx.core as mx
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .metal_kernels import metal_lbs_deform
from .nodes import transform_points

_GLB_MAGIC = 0x46546C67
_GLB_VERSION = 2
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_ARRAY_BUFFER = 34962
_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COMPONENT_TYPES = {np.dtype(v): k for k, v in _DTYPES.items()}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class SimpleMesh:
    vertices: np.ndarray
    faces: np.ndarray
    vertex_colors: np.ndarray | None = None
    source_glb: bytes | None = None

    def copy(self):
        return SimpleMesh(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            vertex_colors=None if self.vertex_colors is None else self.vertex_colors.copy(),
            source_glb=self.source_glb,
        )

    @property
    def edges_unique(self):
        f = self.faces
        e0 = np.stack([f[:, 0], f[:, 1]], axis=1)
        e1 = np.stack([f[:, 1], f[:, 2]], axis=1)
        e2 = np.stack([f[:, 2], f[:, 0]], axis=1)
        edges = np.sort(np.concatenate([e0, e1, e2], axis=0), axis=1)
        return np.unique(edges, axis=0)

    @property
    def face_normals(self):
        v = self.vertices[self.faces]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        l = np.linalg.norm(n, axis=-1, keepdims=True)
        return np.where(l > 1e-12, n / np.maximum(l, 1e-12), np.array([0.0, 1.0, 0.0], dtype=v.dtype))


def _unpack_glb(glb):
    magic, version, _ = struct.unpack_from("<III", glb, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError("not a glTF 2.0 binary (GLB) file")
    json_len, _ = struct.unpack_from("<II", glb, 12)
    gltf = json.loads(glb[20 : 20 + json_len])
    binary = b""
    if 20 + json_len < len(glb):
        bin_len, _ = struct.unpack_from("<II", glb, 20 + json_len)
        binary = glb[28 + json_len : 28 + json_len + bin_len]
    return gltf, binary


def _pack_glb(gltf, binary):
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    return b"".join([
        struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total),
        struct.pack("<II", len(json_bytes), _JSON_CHUNK),
        json_bytes,
        struct.pack("<II", len(binary), _BIN_CHUNK),
        binary,
    ])


def _read_accessor(gltf, binary, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_DTYPES[acc["componentType"]])
    width = _WIDTHS[acc["type"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(binary, dtype, acc["count"] * width, offset).reshape(acc["count"], width)


def load_mesh_file(path):
    lower = path.lower()
    if lower.endswith(".glb"):
        with open(path, "rb") as f:
            glb = f.read()
        gltf, binary = _unpack_glb(glb)
        prim = gltf["meshes"][0]["primitives"][0]
        verts = _read_accessor(gltf, binary, prim["attributes"]["POSITION"]).astype(np.float32).copy()
        if "indices" in prim:
            faces = _read_accessor(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64).copy()
        else:
            faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
        vcols = None
        if "COLOR_0" in prim["attributes"]:
            c = _read_accessor(gltf, binary, prim["attributes"]["COLOR_0"]).astype(np.float32)
            if c.max() > 1.5:
                c = c / 255.0
            vcols = c[:, :3].copy()
        return SimpleMesh(vertices=verts, faces=faces, vertex_colors=vcols, source_glb=glb)
    if lower.endswith(".obj"):
        verts = []
        faces = []
        with open(path, "r") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("f "):
                    parts = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                    for i in range(1, len(parts) - 1):
                        faces.append([parts[0], parts[i], parts[i + 1]])
        return SimpleMesh(
            vertices=np.asarray(verts, dtype=np.float32),
            faces=np.asarray(faces, dtype=np.int64),
            source_glb=None,
        )
    raise ValueError(f"unsupported mesh file: {path}")


def export_simple_glb(vertices, faces):
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    idx = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
    v_bytes = verts.tobytes()
    i_bytes = idx.tobytes()
    pad_v = -len(v_bytes) % 4
    pad_i = -len(i_bytes) % 4
    binary = v_bytes + b"\x00" * pad_v + i_bytes + b"\x00" * pad_i
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes), "target": _ARRAY_BUFFER},
            {"buffer": 0, "byteOffset": len(v_bytes) + pad_v, "byteLength": len(i_bytes), "target": 34963},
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
                "componentType": 5125,
                "count": int(len(idx)),
                "type": "SCALAR",
            },
        ],
    }
    return _pack_glb(gltf, binary)


def sample_mesh_surface(mesh, count, seed):
    verts = mesh.vertices.astype(np.float64)
    faces = mesh.faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = areas.sum()
    probs = areas / max(total, 1e-12)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    face_idx = np.searchsorted(cdf, rng.random(count))
    face_idx = np.clip(face_idx, 0, len(faces) - 1)
    r1 = np.sqrt(rng.random((count, 1)))
    r2 = rng.random((count, 1))
    pts = (1.0 - r1) * v0[face_idx] + r1 * (1.0 - r2) * v1[face_idx] + (r1 * r2) * v2[face_idx]
    fn = mesh.face_normals[face_idx]
    return np.concatenate([pts.astype(np.float32), fn.astype(np.float32)], axis=1)


@dataclass(frozen=True)
class WeldedMesh:
    mesh: SimpleMesh
    vertex_map: np.ndarray
    representatives: np.ndarray
    source: SimpleMesh

    def edges(self):
        edges = np.sort(self.vertex_map[self.source.edges_unique], axis=1)
        return np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)


def weld(mesh, tolerance=1e-3):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    radius = tolerance * float(np.ptp(vertices, axis=0).max())
    pairs = cKDTree(vertices).query_pairs(radius, output_type="ndarray")
    if len(pairs) > 0:
        graph = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
            shape=(len(vertices), len(vertices)),
        )
        _, labels = connected_components(graph, directed=False)
    else:
        labels = np.arange(len(vertices), dtype=np.int64)
    _, first = np.unique(labels, return_index=True)
    faces = labels[np.asarray(mesh.faces)]
    keep = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    welded = SimpleMesh(
        vertices=mesh.vertices[first].copy(),
        faces=faces[keep].astype(np.int64).copy(),
        source_glb=None,
    )
    return WeldedMesh(mesh=welded, vertex_map=labels, representatives=first, source=mesh)


@dataclass
class Skinning:
    indices: np.ndarray
    weights: np.ndarray
    rest_positions: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray

    def deform_metal(self, vertices):
        out = metal_lbs_deform(
            mx.array(vertices, dtype=mx.float32),
            mx.array(self.indices, dtype=mx.uint32),
            mx.array(self.weights, dtype=mx.float32),
            mx.array(self.rest_positions, dtype=mx.float32),
            mx.array(self.rotations, dtype=mx.float32),
            mx.array(self.positions, dtype=mx.float32),
        )
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)

    def for_vertices(self, vertex_map):
        return dataclasses.replace(
            self,
            indices=self.indices[vertex_map],
            weights=self.weights[vertex_map],
        )

    def transformed(self, matrix):
        return dataclasses.replace(
            self,
            rest_positions=transform_points(self.rest_positions, matrix).astype(np.float32),
            positions=transform_points(self.positions, matrix).astype(np.float32),
        )


def _pick_joints_np(vertices, node_indices, num_joints):
    verts = np.asarray(vertices, dtype=np.float32)
    nodes = np.asarray(node_indices, dtype=np.int64)
    num_joints = min(max(num_joints, len(nodes)), len(verts))
    if num_joints == len(nodes):
        return nodes
    tree = cKDTree(verts[nodes])
    dist, _ = tree.query(verts)
    dist = dist.astype(np.float32)
    picks = []
    for _ in range(num_joints - len(nodes)):
        idx = int(np.argmax(dist))
        if dist[idx] <= 0.0:
            break
        picks.append(idx)
        d_new = np.linalg.norm(verts - verts[idx], axis=1)
        dist = np.minimum(dist, d_new)
    if not picks:
        return nodes
    return np.concatenate([nodes, np.asarray(picks, dtype=np.int64)])


def _nearest_weights_np(distances, k_nn, sharpness):
    k = min(k_nn, distances.shape[1])
    part = np.argpartition(distances, k - 1, axis=1)[:, :k]
    rows = np.arange(distances.shape[0])[:, None]
    vals = distances[rows, part]
    order = np.argsort(vals, axis=1)
    indices = part[rows, order]
    nearest = vals[rows, order]
    sq_dist = nearest * nearest
    finite = np.isfinite(sq_dist)
    bw = np.where(finite, sq_dist, 0.0).max(axis=1, keepdims=True)
    bw = np.maximum(bw / (sharpness * sharpness), 1e-8)
    selected = np.exp(-(sq_dist - sq_dist[:, :1]) / (2.0 * bw))
    selected = np.where(finite, selected, 0.0)
    selected = selected / np.maximum(selected.sum(axis=1, keepdims=True), 1e-8)
    return indices.astype(np.int64), selected.astype(np.float32)


def _nearest_rotation_np(matrices):
    u, _, vh = np.linalg.svd(matrices)
    det = np.linalg.det(u @ vh)
    u = u.copy()
    u[..., :, 2] *= det[..., None]
    return u @ vh


class _GeodesicTable:
    def __init__(self, vertices, edges, sources):
        lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        valid = lengths > 0
        e = edges[valid]
        w = lengths[valid]
        n = len(vertices)
        row = np.concatenate([e[:, 0], e[:, 1]])
        col = np.concatenate([e[:, 1], e[:, 0]])
        dat = np.concatenate([w, w])
        self.graph = coo_matrix((dat, (row, col)), shape=(n, n)).tocsr()
        self.vertices = vertices
        self.sources = np.asarray(sources, dtype=np.int64)
        self.distances = np.full((n, len(self.sources)), np.inf, dtype=np.float32)
        self.limits = np.zeros(len(self.sources), dtype=np.float64)

    def search(self, columns, limit):
        columns = columns[self.limits[columns] < limit]
        if len(columns) == 0:
            return
        for chunk in np.array_split(columns, max(1, -(-len(columns) // 128))):
            found = dijkstra(self.graph, directed=False, indices=self.sources[chunk], limit=limit)
            self.distances[:, chunk] = found.T.astype(np.float32)
        self.limits[columns] = limit

    def first_radius(self, rows, n, k):
        rows = np.arange(len(self.vertices)) if rows is None else rows
        sample = rows[np.linspace(0, len(rows) - 1, min(len(rows), 4096)).astype(int)]
        tree = cKDTree(self.vertices[self.sources[:n]])
        euclid, _ = tree.query(self.vertices[sample], k=min(k, n))
        kth = euclid.reshape(len(sample), -1)[:, -1]
        return 1.25 * float(np.quantile(kth, 0.9))

    def complete(self, rows, n, k):
        k = min(k, n)
        rows = np.arange(len(self.vertices)) if rows is None else rows
        columns = np.arange(n)
        _, comp = connected_components(self.graph, directed=False)
        parts = comp[self.sources[:n]]
        short = np.bincount(parts, minlength=int(comp.max()) + 1)[comp[rows]] < k
        if np.any(short):
            self.search(columns[np.isin(parts, comp[rows[short]])], np.inf)
        rows = rows[~short]
        radius = float(self.limits[:n].min())
        size = float(np.linalg.norm(np.ptp(self.vertices, axis=0)))
        while len(rows) > 0:
            block = self.distances[rows, :n]
            kth = np.partition(block, k - 1, axis=1)[:, k - 1]
            rows = rows[~(kth < radius * (1.0 - 1e-6))]
            if len(rows) == 0:
                return
            radius = 1.5 * radius if 1.5 * radius < size else np.inf
            if np.isfinite(radius):
                gap, _ = cKDTree(self.vertices[rows]).query(
                    self.vertices[self.sources[:n]], distance_upper_bound=radius
                )
                self.search(columns[gap <= radius], radius)
            else:
                self.search(columns[np.isin(parts, comp[rows])], radius)


@dataclass
class MeshDeformation:
    num_joints: int = 1024
    graph_k_nn: int = 8
    num_iterations: int = 10
    proximity_weight: float = 0.03
    k_nn: int = 6
    sharpness: float = 3.0
    fast_geodesics: bool = True

    def solve(self, vertices, edges, node_indices, positions, rotations):
        verts = np.asarray(vertices, dtype=np.float32)
        pos = np.asarray(positions, dtype=np.float32)
        rots = np.asarray(rotations, dtype=np.float32)
        nodes = np.asarray(node_indices, dtype=np.int64)
        k = len(nodes)

        node_rots = rots @ np.swapaxes(rots[0], -1, -2)
        node_trans = pos - np.einsum("tkij,kj->tki", node_rots, pos[0])

        joint_indices = _pick_joints_np(verts, nodes, self.num_joints)
        joint_rest = verts[joint_indices]
        distances = self._distances_to_joints(verts, edges, joint_indices, k)
        vertex_joints, vertex_weights = _nearest_weights_np(distances, self.k_nn, self.sharpness)
        joint_dists = distances[joint_indices]
        graph_edges = self._graph_edges(joint_dists)

        start_rots, start_trans = self._start(joint_rest, joint_dists[:, :k], node_rots, node_trans)
        start_rots[:, :k] = node_rots
        start_trans[:, :k] = node_trans

        joint_rots, joint_trans = self._solve_arap(
            joint_rest, graph_edges, pos, start_rots, start_trans
        )
        joint_pos = joint_trans + np.einsum("tmij,mj->tmi", joint_rots, joint_rest)
        return Skinning(
            indices=vertex_joints,
            weights=vertex_weights,
            rest_positions=joint_rest.astype(np.float32),
            positions=joint_pos.astype(np.float32),
            rotations=joint_rots.astype(np.float32),
        )

    def _distances_to_joints(self, vertices, edges, joint_indices, k):
        table = _GeodesicTable(vertices, edges, joint_indices)
        m = len(joint_indices)
        if not self.fast_geodesics:
            table.search(np.arange(m), np.inf)
            return table.distances
        nearest = [
            (None, m, self.k_nn),
            (joint_indices, m, self.graph_k_nn + 1),
            (joint_indices, k, self.k_nn),
        ]
        radius = np.zeros(m, dtype=np.float64)
        for rows, n, kk in nearest:
            radius[:n] = np.maximum(radius[:n], table.first_radius(rows, n, kk))
        for limit in np.unique(radius):
            table.search(np.flatnonzero(radius == limit), float(limit))
        for rows, n, kk in nearest:
            table.complete(rows, n, kk)
        return table.distances

    def _graph_edges(self, joint_dists):
        m = joint_dists.shape[0]
        d = np.minimum(joint_dists, joint_dists.T).copy()
        np.fill_diagonal(d, np.inf)
        kk = min(self.graph_k_nn, m - 1)
        part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
        rows = np.arange(m)[:, None]
        vals = d[rows, part]
        order = np.argsort(vals, axis=1)
        dst = part[rows, order]
        val = vals[rows, order]
        src = np.broadcast_to(rows, dst.shape)
        edges = np.stack([src, dst], axis=-1)
        return edges[np.isfinite(val)].astype(np.int64)

    def _start(self, joint_rest, distances, node_rots, node_trans):
        indices, nearest = _nearest_weights_np(distances, self.k_nn, self.sharpness)
        weights = np.zeros_like(distances, dtype=np.float32)
        np.put_along_axis(weights, indices, nearest, axis=1)
        blended_r = np.einsum("mk,tkij->tmij", weights, node_rots)
        blended_t = np.einsum("mk,tki->tmi", weights, node_trans)
        residual = np.maximum(1.0 - weights.sum(axis=-1), 0.0)
        pos = np.einsum("tmij,mj->tmi", blended_r, joint_rest) + blended_t
        pos = pos + residual[None, :, None] * joint_rest[None]
        eye = np.eye(3, dtype=np.float32)
        start_r = _nearest_rotation_np(blended_r + residual[:, None, None] * eye).astype(np.float32)
        start_t = pos - np.einsum("tmij,mj->tmi", start_r, joint_rest)
        return start_r, start_t.astype(np.float32)

    def _solve_arap(self, joint_rest, edges, targets, start_rots, start_trans):
        num_frames, num_joints = start_trans.shape[:2]
        k = targets.shape[1]
        rest = joint_rest.astype(np.float64)
        src = edges[:, 0]
        dst = edges[:, 1]
        num_edges = len(src)
        rest_off = rest[dst] - rest[src]
        ew = 1.0 / np.maximum(np.sum(rest_off * rest_off, axis=-1), 1e-12)

        edge_ids = np.arange(num_edges, dtype=np.int64)
        m_src = coo_matrix((np.ones(num_edges, dtype=np.float64), (src, edge_ids)), shape=(num_joints, num_edges)).tocsr()
        m_dst = coo_matrix((np.ones(num_edges, dtype=np.float64), (dst, edge_ids)), shape=(num_joints, num_edges)).tocsr()
        m_diff = (m_dst - m_src).tocsr()

        lap = np.zeros((num_joints, num_joints), dtype=np.float64)
        np.add.at(lap, (src, src), ew)
        np.add.at(lap, (dst, dst), ew)
        np.add.at(lap, (src, dst), -ew)
        np.add.at(lap, (dst, src), -ew)

        prox = self.proximity_weight * float(np.diag(lap).mean())
        num_free = num_joints - k
        if num_free > 0:
            system = lap[k:, k:] + prox * np.eye(num_free, dtype=np.float64)
            c_and_lower = cho_factor(system, lower=True)
        fixed = targets.astype(np.float64)
        fixed_pull = np.einsum("fk,tkc->tfc", lap[k:, :k], fixed)

        positions = np.einsum("tmij,mj->tmi", start_rots.astype(np.float64), rest) + start_trans.astype(np.float64)
        positions[:, :k] = fixed
        start_free = positions[:, k:].copy()

        for _ in range(self.num_iterations):
            rotations = self._best_rotations(positions, rest_off, ew, src, dst, m_src)
            rotated = ew[None, :, None] * np.einsum("teij,ej->tei", rotations[:, src], rest_off)
            rhs_flat = m_diff @ rotated.transpose(1, 0, 2).reshape(num_edges, num_frames * 3)
            rhs = rhs_flat.reshape(num_joints, num_frames, 3).transpose(1, 0, 2)
            rhs_free = rhs[:, k:] - fixed_pull + prox * start_free
            if num_free > 0:
                b_mat = rhs_free.transpose(1, 0, 2).reshape(num_free, -1)
                solved = cho_solve(c_and_lower, b_mat)
                positions[:, k:] = solved.reshape(num_free, num_frames, 3).transpose(1, 0, 2)

        rotations = self._best_rotations(positions, rest_off, ew, src, dst, m_src)
        translations = positions - np.einsum("tmij,mj->tmi", rotations, rest)
        return rotations.astype(np.float32), translations.astype(np.float32)

    @staticmethod
    def _best_rotations(positions, rest_off, ew, src, dst, m_src=None):
        t_len, m = positions.shape[:2]
        posed_off = positions[:, dst] - positions[:, src]
        outer = ew[None, :, None, None] * posed_off[..., :, None] * rest_off[None, :, None, :]
        if m_src is not None:
            cov_flat = m_src @ outer.transpose(1, 0, 2, 3).reshape(len(src), t_len * 9)
            cov = cov_flat.reshape(m, t_len, 3, 3).transpose(1, 0, 2, 3)
        else:
            cov = np.zeros((t_len, m, 3, 3), dtype=np.float64)
            for t_idx in range(t_len):
                np.add.at(cov[t_idx], src, outer[t_idx])
        return _nearest_rotation_np(cov)


class _BinaryBuilder:
    def __init__(self, binary, buffer_views, accessors):
        padded = binary + b"\x00" * (-len(binary) % 4)
        self.chunks = [padded]
        self.byte_length = len(padded)
        self.buffer_views = buffer_views
        self.accessors = accessors

    def add_view(self, array, target=None):
        data = np.ascontiguousarray(array).tobytes()
        view = {"buffer": 0, "byteOffset": self.byte_length, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        pad = -len(data) % 4
        self.chunks.append(data + b"\x00" * pad)
        self.byte_length += len(data) + pad
        return len(self.buffer_views) - 1

    def add_accessor(self, view, array, acc_type, offset=0, bounds=False):
        acc = {
            "bufferView": view,
            "componentType": _COMPONENT_TYPES[array.dtype],
            "count": int(array.shape[0]),
            "type": acc_type,
        }
        if offset:
            acc["byteOffset"] = offset
        if bounds:
            acc["min"] = np.atleast_1d(array.min(axis=0)).tolist()
            acc["max"] = np.atleast_1d(array.max(axis=0)).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add(self, array, acc_type, target=None, bounds=False):
        return self.add_accessor(self.add_view(array, target), array, acc_type, bounds=bounds)

    def binary(self):
        return b"".join(self.chunks)


def _quaternions_xyzw(rotations):
    m = rotations.astype(np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    mags = np.sqrt(np.maximum(0.0, np.stack([
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    ], axis=-1)))
    cands = np.stack([
        np.stack([mags[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
        np.stack([m21 - m12, mags[..., 1] ** 2, m10 + m01, m02 + m20], -1),
        np.stack([m02 - m20, m10 + m01, mags[..., 2] ** 2, m12 + m21], -1),
        np.stack([m10 - m01, m20 + m02, m21 + m12, mags[..., 3] ** 2], -1),
    ], axis=-2) / (2.0 * np.maximum(mags[..., None], 0.1))
    best = mags.argmax(axis=-1)[..., None, None]
    wxyz = np.take_along_axis(cands, best, axis=-2)[..., 0, :]
    wxyz /= np.linalg.norm(wxyz, axis=-1, keepdims=True)
    for t in range(1, len(wxyz)):
        flip = np.sum(wxyz[t] * wxyz[t - 1], axis=-1) < 0
        wxyz[t, flip] *= -1
    return wxyz[..., [1, 2, 3, 0]].astype(np.float32)


def skin_glb(source_glb, skinning, fps=24.0, influences=4):
    gltf, binary = _unpack_glb(source_glb)
    prim = gltf["meshes"][0]["primitives"][0]
    mesh_node = next(i for i, n in enumerate(gltf["nodes"]) if n.get("mesh") == 0)
    builder = _BinaryBuilder(binary, gltf["bufferViews"], gltf["accessors"])

    w64 = skinning.weights.astype(np.float64)
    residual = np.clip(1.0 - w64.sum(axis=1, keepdims=True), 0.0, 1.0)
    root = np.zeros_like(skinning.indices[:, :1])
    joints = np.concatenate([skinning.indices + 1, root], axis=1)
    weights = np.concatenate([w64, residual], axis=1)
    order = np.argsort(-weights, axis=1, kind="stable")[:, :influences]
    joints = np.take_along_axis(joints, order, axis=1).astype(np.uint16)
    weights = np.take_along_axis(weights, order, axis=1)
    weights = (weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    prim["attributes"]["JOINTS_0"] = builder.add(joints, "VEC4", _ARRAY_BUFFER)
    prim["attributes"]["WEIGHTS_0"] = builder.add(weights, "VEC4", _ARRAY_BUFFER)

    root_idx = len(gltf["nodes"])
    rest = skinning.rest_positions.astype(np.float32)
    joint_nodes = range(root_idx + 1, root_idx + 1 + len(rest))
    gltf["nodes"].append({"name": "joints", "children": list(joint_nodes)})
    gltf["nodes"] += [{"name": f"joint_{m}", "translation": p.tolist()} for m, p in enumerate(rest)]
    gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(root_idx)
    inv_binds = np.tile(np.eye(4, dtype=np.float32), (len(rest) + 1, 1, 1))
    inv_binds[1:, :3, 3] = -rest
    gltf["skins"] = [{
        "joints": [root_idx, *joint_nodes],
        "inverseBindMatrices": builder.add(inv_binds.transpose(0, 2, 1).reshape(-1, 16), "MAT4"),
        "skeleton": root_idx,
    }]
    gltf["nodes"][mesh_node]["skin"] = 0

    times = np.arange(len(skinning.positions), dtype=np.float32) / np.float32(fps)
    t_acc = builder.add(times, "SCALAR", bounds=True)
    tracks = {
        "translation": (skinning.positions.transpose(1, 0, 2), "VEC3"),
        "rotation": (_quaternions_xyzw(skinning.rotations).transpose(1, 0, 2), "VEC4"),
    }
    samplers, channels = [], []
    for path, (vals, acc_type) in tracks.items():
        vals = np.ascontiguousarray(vals, dtype=np.float32)
        view = builder.add_view(vals)
        for m, node in enumerate(joint_nodes):
            out_acc = builder.add_accessor(view, vals[m], acc_type, offset=m * vals[m].nbytes)
            channels.append({"sampler": len(samplers), "target": {"node": node, "path": path}})
            samplers.append({"input": t_acc, "output": out_acc, "interpolation": "LINEAR"})
    gltf["animations"] = [{"name": "deformation", "samplers": samplers, "channels": channels}]
    gltf["buffers"][0]["byteLength"] = builder.byte_length
    return _pack_glb(gltf, builder.binary())

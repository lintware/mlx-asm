import mlx.core as mx
import numpy as np


def axis_angles(positions, dim, theta=10000.0):
    step = 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim)
    return np.outer(np.asarray(positions, dtype=np.float64), step)


def _tables(angles):
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


class RotaryEmbedding:
    def __init__(self, head_dim, height, width):
        self.space_dim = 2 * (head_dim // 6)
        self.time_dim = head_dim - 2 * self.space_dim
        rows = np.repeat(np.arange(height), width)
        columns = np.tile(np.arange(width), height)
        self._space = np.concatenate(
            [axis_angles(rows, self.space_dim), axis_angles(columns, self.space_dim)], axis=1
        )
        self._cache = {}

    def frames(self, positions):
        key = tuple(positions)
        if key not in self._cache:
            time = np.repeat(axis_angles(positions, self.time_dim), len(self._space), axis=0)
            space = np.tile(self._space, (len(key), 1))
            self._cache = {key: _tables(np.concatenate([time, space], axis=1))}
        return self._cache[key]

    def time_turn(self, offset):
        return _tables(axis_angles([offset], self.time_dim)[0])


def rotate(x, cos, sin):
    a, b = x[..., 0::2].astype(mx.float32), x[..., 1::2].astype(mx.float32)
    turned = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
    return turned.reshape(x.shape).astype(x.dtype)

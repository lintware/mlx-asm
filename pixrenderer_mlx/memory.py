import math

import mlx.core as mx

from .rotary import rotate


def join_ranges(ranges):
    joined = []
    for start, end in sorted(ranges):
        if joined and joined[-1][1] == start:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


class DenseStore:
    def __init__(self, shape, dtype):
        self.values = mx.zeros(shape, dtype=dtype)

    def write(self, start, end, x):
        self.values[:, :, start:end] = x

    def view(self):
        return self.values, None

    def leading(self, end, channels):
        return self.values[:, :, :end, :channels]

    def write_leading(self, x):
        self.values[:, :, : x.shape[2], : x.shape[3]] = x

    def arrays(self):
        return [self.values]


class Int8Store:
    def __init__(self, shape, dtype, paired_channels=0):
        self.dtype = dtype
        self.paired = paired_channels
        self.values = mx.zeros(shape, dtype=mx.int8)
        self.scales = mx.zeros((*shape[:-1], 1), dtype=dtype)

    def _peak(self, x):
        peak = mx.abs(x).max(axis=-1, keepdims=True)
        if not self.paired:
            return peak
        turning = x[..., : self.paired]
        norms = mx.sqrt(mx.square(turning[..., 0::2]) + mx.square(turning[..., 1::2]))
        return mx.maximum(peak, norms.max(axis=-1, keepdims=True))

    @staticmethod
    def _round(x, scales):
        return mx.clip(mx.round(x.astype(mx.float32) / scales.astype(mx.float32)), -127, 127).astype(mx.int8)

    def write(self, start, end, x):
        scales = mx.maximum(self._peak(x.astype(mx.float32)) / 127.0, 1e-20).astype(self.dtype)
        self.scales[:, :, start:end] = scales
        self.values[:, :, start:end] = self._round(x, scales)

    def view(self):
        return self.values, self.scales

    def leading(self, end, channels):
        return self.values[:, :, :end, :channels].astype(self.dtype) * self.scales[:, :, :end]

    def write_leading(self, x):
        end, channels = x.shape[2:]
        self.values[:, :, :end, :channels] = self._round(x, self.scales[:, :, :end])

    def arrays(self):
        return [self.values, self.scales]


class StreamMemory:
    def __init__(
        self,
        layers,
        heads,
        head_dim,
        frame_tokens,
        rotary,
        *,
        block_frames=3,
        recent_frames=9,
        max_distance=38,
        dtype=mx.bfloat16,
        bits=None,
        total_frames=None,
    ):
        self.frame_tokens, self.rotary = frame_tokens, rotary
        self.block_frames, self.recent_frames, self.max_distance = block_frames, recent_frames, max_distance
        self.slot_frames = math.gcd(block_frames, recent_frames)
        self.ring = recent_frames + block_frames
        slots = self.ring
        if total_frames is not None:
            later = max(0, total_frames - block_frames)
            slots = min(self.ring, math.ceil(later / self.slot_frames) * self.slot_frames)
        shape = (1, heads, (1 + 2 * block_frames + 2 * slots) * frame_tokens, head_dim)
        if bits == 8:
            self.keys = [Int8Store(shape, dtype, rotary.time_dim) for _ in range(layers)]
            self.values = [Int8Store(shape, dtype) for _ in range(layers)]
        else:
            self.keys = [DenseStore(shape, dtype) for _ in range(layers)]
            self.values = [DenseStore(shape, dtype) for _ in range(layers)]
        self.originals = None
        self.offset = 0
        self.writes, self.reads = [], []

    def nbytes(self):
        stores = [a for store in (*self.keys, *self.values) for a in store.arrays()]
        return sum(a.nbytes for a in (*stores, *(self.originals or [])))

    def _places(self, start, end, video):
        n, places = self.slot_frames, []
        for frame in range(start, end, n):
            kept = frame if frame < self.block_frames else self.block_frames + (frame - self.block_frames) % self.ring
            at = 1 + 2 * kept + n * video
            places.append((at, at + min(n, end - frame)))
        return places

    def _open(self, writes, reads):
        s = self.frame_tokens
        self.writes = [(a * s, b * s) for a, b in writes]
        self.reads = [(a * s, (b - a) * s) for a, b in join_ranges(reads)]
        return self

    def reference(self):
        return self._open([(0, 1)], [(0, 1)])

    def structure(self, block, frames):
        self._follow(block)
        first = block * self.block_frames
        writes = self._places(first, first + frames, False)
        return self._open(writes, [(0, 1), *writes])

    def video(self, block, frames):
        n, first = self.block_frames, block * self.block_frames
        writes = self._places(first, first + frames, True)
        reads = [(0, 1), *self._places(first, first + frames, False), *writes]
        for start, end in ((0, min(n, first)), (max(n, first - self.recent_frames), first)):
            reads += self._places(start, end, False) + self._places(start, end, True)
        return self._open(writes, reads)

    def store(self, layer, key, value):
        done = 0
        for start, end in self.writes:
            part = slice(done, done + end - start)
            self.keys[layer].write(start, end, key[:, :, part])
            self.values[layer].write(start, end, value[:, :, part])
            done = part.stop
        return self.keys[layer].arrays() + self.values[layer].arrays()

    def read(self, layer):
        return self.keys[layer].view(), self.values[layer].view(), self.reads

    def _follow(self, block):
        offset = 0 if self.max_distance is None else max(0, block * self.block_frames - self.max_distance)
        if offset == self.offset:
            return
        end = (1 + 2 * self.block_frames) * self.frame_tokens
        if self.originals is None:
            self.originals = [mx.contiguous(keys.leading(end, self.rotary.time_dim)) for keys in self.keys]
            mx.eval(self.originals)
        turn = self.rotary.time_turn(offset)
        for keys, original in zip(self.keys, self.originals, strict=True):
            keys.write_leading(rotate(original, *turn))
        mx.eval([keys.arrays() for keys in self.keys])
        self.offset = offset

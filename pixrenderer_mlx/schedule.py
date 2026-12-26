from itertools import pairwise

import numpy as np


def interval_times(num_steps=4, shift=5.0, last_step=0.1):
    raw = 1.0 - np.arange(num_steps, dtype=np.float64) / (num_steps - 1 + last_step)
    raw = np.concatenate([raw, [0.0]]).astype(np.float32)
    return (shift * raw / (1.0 + (shift - 1.0) * raw)).tolist()


def model_time(value):
    return float(np.float32(value * 1000))


def step_intervals(num_steps, shift, last_step):
    times = [model_time(t) for t in interval_times(num_steps, shift, last_step)]
    return list(pairwise(times))


def structure_relaxation(strength):
    if strength <= 0.0:
        return 0.0
    return float(np.clip(np.float32(1.0) - np.float32(strength), 0.0, 0.85))


def sinusoidal_embedding(dim, positions):
    half = dim // 2
    positions = np.asarray(positions, dtype=np.float64)
    angle = np.outer(positions, np.power(10000.0, -np.arange(half, dtype=np.float64) / half))
    return np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def _progress(time, shift):
    sigma = np.asarray(time, dtype=np.float64) / 1000.0
    return np.clip(1.0 - sigma / (shift - (shift - 1.0) * sigma), 0.0, 1.0)


def interval_coefficients(start, end, num_basis=128, shift=5.0):
    a, b = np.broadcast_arrays(_progress(start, shift), _progress(end, shift))
    gap = 1.0 / (num_basis - 1)
    centers = np.linspace(0.0, 1.0, num_basis)
    k = shift - 1.0

    def segment(left, right, slope, at_left):
        length = np.maximum(right - left, 0.0)
        z = 1.0 + k * (1.0 - left)
        mass = shift * length / (z * (z - k * length))
        beta = k * length / z
        small = np.abs(beta) < 1e-3
        safe = np.where(small, 0.5, beta)
        mean = (safe + (1.0 - safe) * np.log1p(-safe)) / np.square(safe)
        mean = np.where(small, 0.5 + beta / 6.0 + beta**2 / 12.0 + beta**3 / 20.0, mean)
        return mass * (at_left + slope * length * mean)

    left, right = np.maximum(a[..., None], centers - gap), np.minimum(b[..., None], centers)
    rising = segment(left, right, 1.0 / gap, 1.0 + (left - centers) / gap)
    left, right = np.maximum(a[..., None], centers), np.minimum(b[..., None], centers + gap)
    falling = segment(left, right, -1.0 / gap, 1.0 - (left - centers) / gap)

    total = shift * (b - a) / ((1.0 + k * (1.0 - a)) * (1.0 + k * (1.0 - b)))
    average = (rising + falling) / np.where(total == 0.0, 1.0, total)[..., None]
    nearest = np.abs(a.astype(np.float32)[..., None] - centers.astype(np.float32))
    point = np.maximum(1.0 - nearest * (num_basis - 1), 0.0)
    return np.where(((b - a) < 1e-6)[..., None], point, average).astype(np.float32)

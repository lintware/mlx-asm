from itertools import pairwise

import mlx.core as mx
import numpy as np

from .memory import StreamMemory
from .metal_ops import make_ops
from .schedule import interval_times, model_time, structure_relaxation
from .transformer import (
    FIRST_FRAME,
    NO_REFERENCE,
    NO_STRUCTURE,
    REFERENCE_IMAGE,
    REFERENCE_POSITION,
    STRUCTURE,
    VIDEO,
    VIDEO_POSITION,
)
from .weights import build_convolutional, build_transformer, read_config

MIN_STRENGTH = 0.25


def to_pixels(frames):
    return mx.array(frames).astype(mx.float32) / 127.5 - 1.0


def to_uint8(frames):
    return mx.round((mx.clip(frames, -1, 1) + 1.0) * 127.5).astype(mx.uint8)


class PixRenderer:
    def __init__(self, config, ops, transformer, structure_encoder, appearance_encoder, readout):
        self.config, self.ops = config, ops
        self.transformer = transformer
        self.structure_encoder = structure_encoder
        self.appearance_encoder = appearance_encoder
        self.readout = readout

    @classmethod
    def from_pretrained(
        cls, folder, ops="auto", bits=None, bake=True, encoder_dtype=mx.float16, readout_dtype=mx.float16
    ):
        config, ops = read_config(folder), make_ops(ops)
        transformer = build_transformer(folder, config, ops, bits, bake)
        return cls(config, ops, transformer, *build_convolutional(folder, config, ops, encoder_dtype, readout_dtype))

    @property
    def frame_shape(self):
        return tuple(16 * n for n in self.transformer.latent_size) + (3,)

    def check_frames(self, frames):
        if frames.shape[1:] != self.frame_shape or str(frames.dtype).split(".")[-1] != "uint8":
            raise ValueError(f"expected uint8 frames of {self.frame_shape}, got {frames.dtype} {tuple(frames.shape)}")
        return frames

    def encode_image(self, image):
        return self.appearance_encoder(to_pixels(self.check_frames(image[None])))

    def _reference(self, first_frame, reference_image):
        if first_frame is not None and reference_image is not None:
            raise ValueError("give a first frame or a reference image, not both")
        if first_frame is not None:
            return self.encode_image(first_frame), FIRST_FRAME
        if reference_image is not None:
            return self.encode_image(reference_image), REFERENCE_IMAGE
        return None, NO_REFERENCE

    def stream(
        self,
        *,
        text,
        first_frame=None,
        reference_image=None,
        strength=1.0,
        seed=0,
        num_frames=None,
        fast=False,
        kv_bits=None,
        noise=None,
        structure_noise=None,
    ):
        if strength != 0.0 and not MIN_STRENGTH <= strength <= 1.0:
            raise ValueError(f"strength goes from {MIN_STRENGTH} to 1, or is 0 to ignore the structure")
        reference, role = self._reference(first_frame, reference_image)
        return Stream(
            self,
            text=mx.array(text),
            reference=reference,
            role=role,
            strength=strength,
            seed=seed,
            num_frames=num_frames,
            preset=self.config["fast"] if fast else self.config,
            kv_bits=kv_bits,
            noise=noise,
            structure_noise=structure_noise,
        )

    def render(self, structure, **options):
        stream = self.stream(num_frames=len(structure), **options)
        total = len(structure) + (1 - len(structure)) % 4
        start = 0
        while start < total:
            stop = min(start + stream.next_frames, total)
            part = structure[start:stop]
            missing = stop - start - len(part)
            if missing:
                part = np.concatenate([part, np.repeat(structure[-1:], missing, axis=0)])
            yield np.array(stream.render(part))[: len(structure) - start]
            start = stop


class Stream:
    def __init__(
        self, renderer, *, text, reference, role, strength, seed, num_frames, preset, kv_bits, noise, structure_noise
    ):
        self.renderer, self.model = renderer, renderer.transformer
        config, model = renderer.config, self.model
        self.block_frames = config["block_frames"]
        self.times = [interval_times(n, config["shift"], config["last_step"]) for n in preset["num_steps"]]
        self.anchor = reference if role == FIRST_FRAME else None
        self.block = self.latents = 0
        self.ended = False
        self.encoder_slots = self.readout_state = self.unsaved = None
        total = None if num_frames is None else (num_frames + 2) // 4 + 1
        short = total is not None and total <= config["window_latents"]
        self.memory = StreamMemory(
            len(model.blocks),
            model.num_heads,
            model.dim // model.num_heads,
            model.frame_tokens,
            model.rotary,
            block_frames=self.block_frames,
            recent_frames=preset["recent_frames"],
            max_distance=None if short else config["max_distance"],
            dtype=model.dtype,
            bits=kv_bits,
            total_frames=total,
        )
        self.text = model.embed_text(text)
        self.use_structure = strength > 0.0
        self.relax = structure_relaxation(strength)
        self._key = mx.random.key(seed)
        self.noise, self.structure_noise = noise, structure_noise
        if total is not None:
            self.noise = self._randn(total) if noise is None else noise
            if self.relax and structure_noise is None:
                self.structure_noise = self._randn(total)
        latent = model.no_reference if reference is None else reference
        modulation, _ = model.embed_time([0.0])
        tokens = model.patchify(latent, role)
        model(tokens, modulation, [REFERENCE_POSITION], self.text, self.memory.reference(), keys_only=True)

    def _randn(self, frames):
        self._key, key = mx.random.split(self._key)
        return mx.random.normal((frames, *self.model.latent_size, self.model.latent_dim), key=key)

    def _draw(self, tape, frames):
        return self._randn(frames) if tape is None else tape[self.latents : self.latents + frames]

    def _check(self, frames):
        if self.ended:
            raise ValueError("a short block has ended this stream, open a new one to go on")
        if not 0 < frames <= self.next_frames or (self.next_frames - frames) % 4:
            raise ValueError(f"this block takes {self.next_frames} frames, or 4 or 8 fewer to end. Got {frames}")
        if self.noise is not None and self.latents + (frames + 3) // 4 > len(self.noise):
            raise ValueError("this block goes beyond the num_frames that the stream was opened with")

    @property
    def next_frames(self):
        return 4 * self.block_frames - (3 if self.block == 0 else 0)

    def _positions(self, first, frames):
        return range(first + VIDEO_POSITION, first + frames + VIDEO_POSITION)

    def _times(self, value, frames):
        times = [model_time(value)] * frames
        if self.anchor is not None and self.block == 0:
            times[0] = 0.0
        return times

    def _pin(self, latent):
        if self.anchor is None or self.block > 0:
            return latent
        return mx.concatenate([self.anchor.astype(latent.dtype), latent[1:]])

    def _read_structure(self, frames):
        n = (len(frames) + 3) // 4
        if self.use_structure:
            pixels = to_pixels(self.renderer.check_frames(frames))
            latent, self.encoder_slots = self.renderer.structure_encoder(pixels, self.encoder_slots)
            if self.relax:
                noise = self._draw(self.structure_noise, n)
                latent = (1.0 - self.relax) * latent.astype(mx.float32) + self.relax * noise
            role = STRUCTURE
        else:
            latent, role = mx.repeat(self.model.no_structure, n, axis=0), NO_STRUCTURE
        modulation, _ = self.model.embed_time([model_time(self.relax)] * n)
        tokens, positions = self.model.patchify(latent, role), self._positions(self.latents, n)
        memory = self.memory.structure(self.block, n)
        self.model(tokens, modulation, positions, self.text, memory, keys_only=True)
        return n

    def save(self):
        if self.unsaved is None:
            return
        block, first, latent = self.unsaved
        self.unsaved = None
        n = len(latent)
        modulation, _ = self.model.embed_time([0.0] * n)
        tokens, positions = self.model.patchify(latent, VIDEO), self._positions(first, n)
        self.model(tokens, modulation, positions, self.text, self.memory.video(block, n), keys_only=True)

    def denoise(self, x, n):
        positions = self._positions(self.latents, n)
        for start, end in pairwise(self.times[min(self.block, 1)]):
            x = self._pin(x)
            begins, ends = self._times(start, n), self._times(end, n)
            modulation, embedding = self.model.embed_time(begins)
            memory = self.memory.video(self.block, n)
            hidden = self.model(self.model.patchify(x, VIDEO), modulation, positions, self.text, memory)
            x = x + (end - start) * self.model.velocity(hidden, embedding, list(zip(begins, ends, strict=True)))
            mx.eval(x, hidden)
        return self._pin(x).astype(self.model.dtype), hidden

    def render(self, structure, as_uint8=True):
        self._check(len(structure))
        self.renderer.check_frames(structure)
        self.save()
        n = self._read_structure(structure)
        x, hidden = self.denoise(self._draw(self.noise, n), n)
        tokens = hidden.reshape(n, *self.model.grid, self.model.dim)
        frames, self.readout_state = self.renderer.readout.decode(tokens, self.readout_state)
        self.unsaved = (self.block, self.latents, x)
        self.ended = len(structure) < self.next_frames
        self.block, self.latents = self.block + 1, self.latents + n
        frames = to_uint8(frames) if as_uint8 else mx.clip(frames, -1, 1)
        mx.eval(frames, self.readout_state)
        return frames

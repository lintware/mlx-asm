import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .encoders import AppearanceEncoder, StructureEncoder
from .readout import PixelReadout
from .schedule import step_intervals
from .transformer import RendererTransformer

FORMAT = "pixrenderer_mlx"


def remap_transformer(name, x):
    if name == "patch_embedding.weight":
        return x.reshape(x.shape[0], -1)
    if name in ("no_reference", "no_structure"):
        return x[0].transpose(1, 2, 3, 0)
    return x


def remap_convolutional(name, x):
    if name.endswith("short_time.weight"):
        return None
    if x.ndim < 4:
        return x
    if x.ndim == 4:
        return x.transpose(0, 2, 3, 1)
    if x.shape[0] == 1:
        return x.reshape(-1)
    if name.endswith("dw_time.weight"):
        return x.reshape(x.shape[0], 3).T
    if name.endswith("time_conv.weight"):
        return x[..., 0, 0].transpose(0, 2, 1).reshape(x.shape[0], -1)
    if x.shape[-1] == 1:
        return x.reshape(x.shape[:2])
    return x[:, :, 0].transpose(0, 2, 3, 1)


def read_state(folder, name):
    state = {}
    for file in sorted(Path(folder).glob(f"{name}*.safetensors")):
        state.update(mx.load(str(file)))
    if not state:
        raise FileNotFoundError(f"no {name} weights in {folder}")
    return state


def load_into(model, state, remap, dtype):
    items = []
    for name, x in state.items():
        x = remap(name, x) if remap else x
        if x is not None:
            keep = re.search(r"\.(scales|biases)$|map_", name) or not mx.issubdtype(x.dtype, mx.floating)
            items.append((name, x if keep else x.astype(dtype)))
    model.load_weights(items, strict=True)
    return model


def read_config(folder, variant="streaming"):
    raw = json.loads((Path(folder) / "config.json").read_text())
    return {**raw["common"], **raw[variant], "conversion": raw.get("conversion")}


def quantize_blocks(model, bits=8, group_size=64):
    for block in model.blocks:
        nn.quantize(block, group_size=group_size, bits=bits)
    return model


def head_intervals(config):
    presets = [config["num_steps"], config["fast"]["num_steps"]]
    counts = sorted({n for steps in presets for n in steps})
    pairs = {pair for n in counts for pair in step_intervals(n, config["shift"], config["last_step"])}
    return [[0.0, 0.0], *[list(pair) for pair in sorted(pairs)]]


def build_transformer(folder, config, ops, bits=None, bake=True, dtype=mx.bfloat16):
    done = config["conversion"]
    model = RendererTransformer(ops, **config["transformer"])
    if done:
        if done["bits"]:
            quantize_blocks(model, done["bits"])
        model.head.head.reserve_maps(len(head_intervals(config)))
    remap = None if done else remap_transformer
    load_into(model, read_state(Path(folder) / "streaming", "transformer"), remap, dtype)
    if not done:
        if bits:
            quantize_blocks(model, bits)
        if bake:
            model.head.head.bake(head_intervals(config))
    return ops.prepare(model)


def build_convolutional(folder, config, ops, encoder_dtype=mx.float16, readout_dtype=mx.float16):
    remap = None if config["conversion"] else remap_convolutional
    streaming, encoders = Path(folder) / "streaming", Path(folder) / "encoders"
    dim = config["transformer"]["dim"]
    return (
        load_into(StructureEncoder(), read_state(streaming, "structure_encoder"), remap, encoder_dtype),
        load_into(AppearanceEncoder(), read_state(encoders, "appearance_encoder"), remap, encoder_dtype),
        load_into(PixelReadout(ops, dim), read_state(streaming, "readout"), remap, readout_dtype),
    )

import argparse
import json
import re
import shutil
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from .ops import MlxOps
from .weights import FORMAT, build_convolutional, build_transformer, read_config


def save(module, file, prefix=""):
    file.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(file), {prefix + name: x for name, x in tree_flatten(module.parameters())})


def convert_renderer(source, target, bits=None):
    source, target = Path(source), Path(target)
    config = read_config(source)
    if config["conversion"]:
        raise ValueError(f"{source} is already converted")
    ops = MlxOps()
    model = build_transformer(source, config, ops, bits)
    blocks = model.pop("blocks")
    save(model, target / "streaming" / "transformer-base.safetensors")
    for i, block in enumerate(blocks):
        save(block, target / "streaming" / f"transformer-{i:02d}.safetensors", f"blocks.{i}.")
        blocks[i] = None
        mx.clear_cache()
    structure, appearance, readout = build_convolutional(source, config, ops)
    save(structure, target / "streaming" / "structure_encoder.safetensors")
    save(readout, target / "streaming" / "readout.safetensors")
    save(appearance, target / "encoders" / "appearance_encoder.safetensors")
    raw = json.loads((source / "config.json").read_text())
    raw["conversion"] = {"format": FORMAT, "bits": bits}
    (target / "config.json").write_text(json.dumps(raw, indent=2))


def convert_text_encoder(source, target):
    import torch

    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    state = torch.load(source / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", mmap=True, weights_only=True)
    groups = {}
    for name, x in state.items():
        block = re.match(r"blocks\.(\d+)\.(.+)", name)
        place, short = (int(block[1]) + 1, block[2]) if block else (0 if "token" in name else 99, name)
        groups.setdefault(place, {})[short] = x
    for place, tensors in groups.items():
        arrays = {
            name: mx.array(x.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()).view(mx.bfloat16)
            for name, x in tensors.items()
        }
        mx.save_safetensors(str(target / f"text_encoder-{place:02d}.safetensors"), arrays)
    shutil.copy(source / "google" / "umt5-xxl" / "tokenizer.json", target / "tokenizer.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("renderer", "text"))
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("--bits", type=int, choices=(8,))
    a = p.parse_args()
    if a.part == "text":
        convert_text_encoder(a.source, a.target)
    else:
        convert_renderer(a.source, a.target, a.bits)


if __name__ == "__main__":
    main()

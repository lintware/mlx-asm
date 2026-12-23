#!/usr/bin/env python3
"""Rewrite a DFlash2 draft GGUF with the weights of a DFlash2 safetensors checkpoint.

usage: dflash2_safetensors_to_gguf.py TEMPLATE.gguf MODEL.safetensors OUT.gguf

TEMPLATE.gguf supplies the metadata, tokenizer and tensor layout (for example
ggml-org's Qwen4-35B-A3B-Dflash2-Q8_0.gguf). Every tensor is replaced by the
matching safetensors tensor, quantised to the template's own type (F32 or Q8_0).
"""
import json
import shutil
import struct
import sys

import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_F32 = 0
GGML_Q8_0 = 8
BLOCK = 32

LAYER_NAMES = {
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
}
TOP_NAMES = {
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "fc.weight": "fc.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}


def safetensors_name(gguf_name):
    if gguf_name in TOP_NAMES:
        return TOP_NAMES[gguf_name]
    _, index, rest = gguf_name.split(".", 2)
    return f"layers.{index}.{LAYER_NAMES[rest]}"


def read_string(f):
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", "replace")


def skip_value(f, kind):
    if kind == 8:
        read_string(f)
    elif kind == 9:
        element_kind, count = struct.unpack("<IQ", f.read(12))
        if element_kind in SCALARS:
            f.seek(struct.calcsize(SCALARS[element_kind]) * count, 1)
        else:
            for _ in range(count):
                skip_value(f, element_kind)
    else:
        f.seek(struct.calcsize(SCALARS[kind]), 1)


def read_alignment(f, kind):
    if kind == 4:
        return struct.unpack("<I", f.read(4))[0]
    skip_value(f, kind)
    return None


def gguf_tensors(path):
    with open(path, "rb") as f:
        _, _, tensor_count, kv_count = struct.unpack("<IIQQ", f.read(24))
        alignment = 32
        for _ in range(kv_count):
            key = read_string(f)
            (kind,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment":
                alignment = read_alignment(f, kind) or alignment
            else:
                skip_value(f, kind)
        tensors = []
        for _ in range(tensor_count):
            name = read_string(f)
            (rank,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{rank}Q", f.read(8 * rank))
            kind, offset = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, kind, offset))
        data_start = (f.tell() + alignment - 1) // alignment * alignment
    return tensors, data_start


def open_safetensors(path):
    with open(path, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
    return header, np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_size)


def tensor_f32(header, blob, name):
    entry = header[name]
    begin, end = entry["data_offsets"]
    raw = np.asarray(blob[begin:end])
    if entry["dtype"] == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    if entry["dtype"] == "F16":
        return raw.view("<f2").astype(np.float32)
    if entry["dtype"] == "F32":
        return raw.view("<f4").astype(np.float32)
    raise SystemExit(f"unsupported dtype {entry['dtype']} for {name}")


def q8_0_bytes(values):
    blocks = values.reshape(-1, BLOCK)
    scale = np.abs(blocks).max(axis=1) / 127.0
    inverse = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0)
    codes = np.rint(blocks * inverse[:, None]).clip(-127, 127).astype(np.int8)
    packed = np.zeros((blocks.shape[0], 2 + BLOCK), dtype=np.uint8)
    packed[:, :2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = codes.view(np.uint8)
    return packed.tobytes()


def q8_0_values(raw, count):
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2 + BLOCK)
    scale = packed[:, :2].copy().view("<f2").astype(np.float32)
    return (packed[:, 2:].view(np.int8).astype(np.float32) * scale).reshape(-1)[:count]


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    template_path, safetensors_path, out_path = sys.argv[1:4]
    tensors, data_start = gguf_tensors(template_path)
    header, blob = open_safetensors(safetensors_path)
    shutil.copyfile(template_path, out_path)
    with open(out_path, "r+b") as out:
        for name, dims, kind, offset in tensors:
            source = safetensors_name(name)
            count = int(np.prod(dims))
            expected = list(reversed(dims))
            if list(header[source]["shape"]) != expected:
                raise SystemExit(f"shape mismatch {name}: {header[source]['shape']} vs {expected}")
            values = tensor_f32(header, blob, source)
            out.seek(data_start + offset)
            if kind == GGML_F32:
                old = np.frombuffer(out.read(count * 4), dtype="<f4")
                payload = values.astype("<f4").tobytes()
            elif kind == GGML_Q8_0:
                size = count // BLOCK * (2 + BLOCK)
                old = q8_0_values(out.read(size), count)
                payload = q8_0_bytes(values)
            else:
                raise SystemExit(f"unsupported template tensor type {kind} for {name}")
            similarity = float(np.dot(old, values) / (np.linalg.norm(old) * np.linalg.norm(values) + 1e-30))
            out.seek(data_start + offset)
            out.write(payload)
            print(f"{name:34s} <- {source:48s} cos_to_template={similarity:.4f}")


if __name__ == "__main__":
    main()

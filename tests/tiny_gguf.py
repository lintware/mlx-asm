"""Write a tiny random Qwen3-shaped GGUF so tests need no model download."""
import random
import struct

EMBD, FF, HEADS, KV_HEADS, HEAD_DIM, LAYERS = 32, 64, 2, 1, 32, 2
F32, Q8_0 = 0, 8


def s(text):
    raw = text if isinstance(text, bytes) else text.encode()
    return struct.pack("<Q", len(raw)) + raw


def byte_symbols():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    out, extra = {}, 0
    for b in range(256):
        if b in keep:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return [out[b] for b in range(256)]


SPECIALS = [("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3),
            ("<think>", 4), ("</think>", 4)]


def build(path, overrides=None, tensor_patch=None, truncate=None, types_len=None, specials=None):
    """overrides: metadata key -> (type, value). tensor_patch: name -> dict(dims/type/offset/ndims)."""
    rng = random.Random(1)
    sp = SPECIALS if specials is None else specials
    tokens = byte_symbols() + [t for t, _ in sp]
    types = [1] * 256 + [k for _, k in sp]
    vocab = len(tokens)
    meta = {
        "general.architecture": (8, "qwen3"),
        "general.alignment": (4, 32),
        "qwen3.block_count": (4, LAYERS),
        "qwen3.embedding_length": (4, EMBD),
        "qwen3.feed_forward_length": (4, FF),
        "qwen3.attention.head_count": (4, HEADS),
        "qwen3.attention.head_count_kv": (4, KV_HEADS),
        "qwen3.attention.key_length": (4, HEAD_DIM),
        "qwen3.context_length": (4, 40960),
        "qwen3.rope.freq_base": (6, 1e6),
        "qwen3.attention.layer_norm_rms_epsilon": (6, 1e-6),
        "tokenizer.ggml.eos_token_id": (4, 258),
        "tokenizer.ggml.bos_token_id": (4, 256),
    }
    meta.update(overrides or {})
    kv = b""
    for key, (kind, value) in meta.items():
        kv += s(key) + struct.pack("<I", kind)
        kv += s(value) if kind == 8 else struct.pack("<f" if kind == 6 else "<I", value)
    kv += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab) + b"".join(map(s, tokens))
    types = types if types_len is None else types[:types_len]
    kv += s("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types)) + struct.pack(f"<{len(types)}i", *types)
    kv += s("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0)

    qd, kd = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    tensors = [("token_embd.weight", [EMBD, vocab], Q8_0), ("output_norm.weight", [EMBD], F32)]
    for l in range(LAYERS):
        p = f"blk.{l}."
        tensors += [(p + "attn_norm.weight", [EMBD], F32), (p + "ffn_norm.weight", [EMBD], F32),
                    (p + "attn_q_norm.weight", [HEAD_DIM], F32), (p + "attn_k_norm.weight", [HEAD_DIM], F32),
                    (p + "attn_q.weight", [EMBD, qd], Q8_0), (p + "attn_k.weight", [EMBD, kd], Q8_0),
                    (p + "attn_v.weight", [EMBD, kd], Q8_0), (p + "attn_output.weight", [qd, EMBD], Q8_0),
                    (p + "ffn_gate.weight", [EMBD, FF], Q8_0), (p + "ffn_up.weight", [EMBD, FF], Q8_0),
                    (p + "ffn_down.weight", [FF, EMBD], Q8_0)]
    info, data = b"", b""
    for name, dims, kind in tensors:
        n = 1
        for d in dims:
            n *= d
        offset = len(data)
        if kind == F32:
            data += struct.pack(f"<{n}f", *([1.0] * n))
        else:
            for block in range(n // 32):
                # Zero rows for control tokens keep them out of the top 20, so
                # default sampling never ends a generation early.
                special = name == "token_embd.weight" and block * 32 // EMBD >= 256
                data += b"\x00\x1c" + (bytes(32) if special else bytes(rng.randrange(256) for _ in range(32)))
        data += b"\0" * (-len(data) % 32)
        patch = (tensor_patch or {}).get(name, {})
        d = patch.get("dims", dims)
        info += s(patch.get("name", name)) + struct.pack("<I", patch.get("ndims", len(d)))
        info += struct.pack(f"<{len(d)}Q", *d)
        info += struct.pack("<IQ", patch.get("type", kind), patch.get("offset", offset))
    blob = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta) + 3) + kv + info
    blob += b"\0" * (-len(blob) % 32) + data
    if truncate is not None:
        blob = blob[:truncate] if truncate >= 0 else blob[:len(blob) + truncate]
    with open(path, "wb") as f:
        f.write(blob)
    return path

#!/usr/bin/env python3
"""Malformed GGUF files must be refused with exit code 1, never crash."""
import concurrent.futures
import os
import struct
import subprocess
import sys
import tempfile

import tiny_gguf as T

BIN = sys.argv[1]
U32, F32 = 4, 6


def meta(key, value, kind=U32):
    return dict(overrides={key: (kind, value)})


def tensor(target, **patch):
    return dict(tensor_patch={target: patch})


Q = "qwen3."
BUILT = {
    "truncated data": dict(truncate=-1000),
    "truncated header": dict(truncate=3000),
    "kv heads zero": meta(Q + "attention.head_count_kv", 0),
    "kv heads not divisor": meta(Q + "attention.head_count_kv", 3),
    "heads zero": meta(Q + "attention.head_count", 0),
    "heads huge": meta(Q + "attention.head_count", 0x40000000),
    "layers zero": meta(Q + "block_count", 0),
    "layers huge": meta(Q + "block_count", 0xFFFFFFFF),
    "ff mismatch": meta(Q + "feed_forward_length", 4096),
    "embd mismatch": meta(Q + "embedding_length", 64),
    "embd not multiple of 32": meta(Q + "embedding_length", 33),
    "head dim mismatch": meta(Q + "attention.key_length", 64),
    "eps nan": meta(Q + "attention.layer_norm_rms_epsilon", float("nan"), F32),
    "rope zero": meta(Q + "rope.freq_base", 0.0, F32),
    "alignment zero": meta("general.alignment", 0),
    "alignment odd": meta("general.alignment", 33),
    "eos out of range": meta("tokenizer.ggml.eos_token_id", 1 << 30),
    "short token types": dict(types_len=10),
    "offset past end": tensor("blk.0.attn_q.weight", offset=1 << 40),
    "offset wraps": tensor("blk.0.attn_q.weight", offset=(1 << 64) - 32),
    "offset misaligned": tensor("blk.0.attn_q.weight", offset=1),
    "dims overflow": tensor("blk.0.attn_q.weight", dims=[1 << 33, 1 << 33]),
    "dims too small": tensor("blk.0.attn_q.weight", dims=[32, 1]),
    "ndims huge": tensor("blk.0.attn_q.weight", ndims=1 << 30),
    "norm not f32": tensor("blk.0.attn_q_norm.weight", type=1),
    "missing tensor": tensor("blk.1.ffn_up.weight", name="nope"),
}
head = lambda nt, nk: b"GGUF" + struct.pack("<IQQ", 3, nt, nk)
RAW = {
    "empty": b"",
    "bad magic": b"NOPE" + b"\0" * 64,
    "no metadata": head(0, 0) + b"\0" * 64,
    "huge tensor count": head(1 << 58, 0) + b"\0" * 64,
    "huge kv count": head(0, 1 << 60) + b"\0" * 64,
    "huge token count": head(0, 1) + T.s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 1 << 60) + b"\0" * 64,
    "huge type count": head(0, 1) + T.s("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, 1 << 62) + b"\0" * 64,
    "huge string": head(0, 1) + struct.pack("<Q", (1 << 64) - 1) + b"\0" * 64,
    "deep nested arrays": head(0, 1) + T.s("x") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 400000,
}


def run(path):
    p = subprocess.run([BIN, path, "-p", "hi", "-n", "2", "--threads", "2"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=50)
    return p.returncode, p.stderr.decode(errors="replace")


def main():
    failures = 0
    with tempfile.TemporaryDirectory() as d:
        paths = {"valid": T.build(os.path.join(d, "valid.gguf"))}
        for i, (name, kw) in enumerate(BUILT.items()):
            paths[name] = T.build(os.path.join(d, f"b{i}.gguf"), **kw)
        for i, (name, raw) in enumerate(RAW.items()):
            paths[name] = os.path.join(d, f"r{i}.gguf")
            with open(paths[name], "wb") as f:
                f.write(raw)
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            results = dict(zip(paths, ex.map(run, paths.values())))
    for name, (code, err) in results.items():
        want = 0 if name == "valid" else 1
        ok = code == want and "Sanitizer" not in err and "runtime error" not in err
        print(f"{name:26s} exit={code:<4d} {'ok' if ok else 'FAIL'}")
        if not ok:
            failures += 1
            print("   ", err.strip()[-300:])
    print(f"{'FAILED' if failures else 'ALL PASSED'} ({failures} failures)")
    return failures != 0


sys.exit(main())

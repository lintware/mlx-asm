import hashlib
import html
import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np

MAX_TOKENS = 512
HEADS = 64
BUCKETS = 32
MAX_DISTANCE = 128


def clean(text):
    import ftfy

    return re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text)))).strip()


def relative_buckets(length):
    relative = np.arange(length)[None] - np.arange(length)[:, None]
    half, exact = BUCKETS // 2, BUCKETS // 4
    distance = np.abs(relative)
    scaled = np.log(np.maximum(distance, 1) / exact) / np.log(MAX_DISTANCE / exact) * (half - exact)
    far = np.minimum(exact + scaled.astype(np.int64), half - 1)
    return (relative > 0) * half + np.where(distance < exact, distance, far)


def rms_norm(x, weight):
    return mx.fast.rms_norm(x, weight.astype(x.dtype), 1e-6)


def project(x, weight):
    return x @ weight.astype(x.dtype).T


def gelu(x):
    return 0.5 * x * (1.0 + mx.tanh(np.sqrt(2.0 / np.pi).item() * (x + 0.044715 * x * x * x)))


def read_rows(file, name, rows):
    with open(file, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        entry = json.loads(f.read(size))[name]
    if entry["dtype"] != "BF16":
        raise ValueError(f"{name} is stored as {entry['dtype']}, expected BF16")
    table = np.memmap(file, np.uint16, "r", 8 + size + entry["data_offsets"][0], tuple(entry["shape"]))
    return mx.array(np.ascontiguousarray(table[rows])).view(mx.bfloat16)


class TextEncoder:
    def __init__(self, folder):
        self.folder = Path(folder)

    def tokenize(self, prompt):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.enable_truncation(MAX_TOKENS)
        return tokenizer.encode(clean(prompt)).ids

    def _block(self, x, w, bias):
        n = x.shape[1]

        def linear(name, y):
            return project(y, w[name + ".weight"])

        y = rms_norm(x, w["norm1.weight"])
        q, k, v = (linear(f"attn.{c}", y).reshape(1, n, HEADS, -1).transpose(0, 2, 1, 3) for c in "qkv")
        table = w["pos_embedding.embedding.weight"].astype(x.dtype)[bias].transpose(2, 0, 1)[None]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=table)
        x = x + linear("attn.o", y.transpose(0, 2, 1, 3).reshape(1, n, -1))
        y = rms_norm(x, w["norm2.weight"])
        return x + linear("ffn.fc2", linear("ffn.fc1", y) * gelu(linear("ffn.gate.0", y)))

    def encode_ids(self, ids):
        files = sorted(self.folder.glob("text_encoder-*.safetensors"))
        x = read_rows(files[0], "token_embedding.weight", ids)[None].astype(mx.float32)
        bias = mx.array(relative_buckets(len(ids)))
        for file in files[1:-1]:
            x = self._block(x, mx.load(str(file)), bias)
            mx.eval(x)
            mx.clear_cache()
        return rms_norm(x, mx.load(str(files[-1]))["norm.weight"])[0].astype(mx.bfloat16)

    def __call__(self, prompt):
        return self.encode_ids(self.tokenize(prompt))


def prompt_file(cache, prompt):
    return Path(cache) / f"{hashlib.sha256(clean(prompt).encode()).hexdigest()[:24]}.safetensors"


def cached_prompt(prompt, cache, encoder_folder=None):
    file = prompt_file(cache, prompt)
    if file.exists():
        return mx.load(str(file))["text"]
    if encoder_folder is None:
        raise FileNotFoundError("this prompt is not cached yet, give the text encoder folder once")
    text = TextEncoder(encoder_folder)(prompt)
    file.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(file), {"text": text})
    return text

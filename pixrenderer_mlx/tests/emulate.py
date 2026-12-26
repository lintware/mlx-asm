import ctypes
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

SHIM = Path(__file__).with_name("metal_shim.h")
BUILD = Path.home() / ".cache" / "pixrenderer-work" / "emulated"
TYPES = {
    mx.bfloat16: ("bfloat16_t", np.uint16),
    mx.float32: ("float", np.float32),
    mx.int8: ("int8_t", np.int8),
    mx.uint32: ("uint", np.uint32),
}
GUARD = 64


def translate(source):
    source = re.sub(r"\bthreadgroup (\w+) (\w+)\[", r"static \1 \2[", source)
    source = re.sub(r"\b(device|threadgroup|thread) (const )?(?=\w+\s*\*|\w+\*)", r"\2", source)
    return source.replace("bfloat16_t xb[8];", "alignas(16) bfloat16_t xb[8];").replace(
        "bfloat16_t yb[8], sb[8];", "alignas(16) bfloat16_t yb[8]; alignas(16) bfloat16_t sb[8];"
    ).replace("bfloat16_t ob[8];", "alignas(16) bfloat16_t ob[8];").replace(
        "bfloat kb[8], vb[8];", "alignas(16) bfloat kb[8]; alignas(16) bfloat vb[8];"
    ).replace("static bfloat ", "alignas(16) static bfloat ")


def build(kernel, input_types, output_types, template):
    constants = []
    for name, value in template:
        if isinstance(value, mx.Dtype):
            constants.append(f"typedef {TYPES[value][0]} {name};")
        else:
            constants.append(f"static constexpr int {name} = {int(value)};")
    names = [*kernel.inputs, *kernel.outputs]
    types = [f"const {t}" for t in input_types] + list(output_types)
    buffers = "\n".join(f"static {t} *{n};" for t, n in zip(types, names, strict=True))
    bind = "\n".join(f"{n} = ({t} *)buffers[{i}];" for i, (t, n) in enumerate(zip(types, names, strict=True)))
    code = "\n".join(
        [
            f'#include "{SHIM}"',
            "namespace emulated {",
            *constants,
            buffers,
            "static void body() {",
            translate(kernel.source),
            "}",
            "}",
            'extern "C" void run(void **buffers, const uint *g, const uint *t) {',
            "using namespace emulated;",
            bind,
            "run_grid(body, uint3{g[0], g[1], g[2]}, uint3{t[0], t[1], t[2]});",
            "}",
        ]
    )
    digest = hashlib.sha256((code + SHIM.read_text()).encode()).hexdigest()[:16]
    BUILD.mkdir(parents=True, exist_ok=True)
    library = BUILD / f"{kernel.name}-{digest}.so"
    if not library.exists():
        unit = library.with_suffix(f".{os.getpid()}.cpp")
        partial = library.with_suffix(f".{os.getpid()}.so")
        unit.write_text(code)
        command = [sys.executable, "-m", "ziglang", "c++", "-O2", "-std=c++17", "-fPIC", "-shared", "-w"]
        checks = ["-fsanitize=alignment,bounds,shift", "-fsanitize-trap=alignment,bounds,shift"]
        subprocess.run([*command, *checks, str(unit), "-o", str(partial)], check=True)
        partial.replace(library)
    return ctypes.CDLL(str(library))


def raw(x):
    x = mx.contiguous(x)
    kind = TYPES[x.dtype][1]
    return np.array(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x).astype(kind, copy=False)


def aligned(count, kind):
    size = np.dtype(kind).itemsize
    block = np.zeros(count * size + 2 * GUARD + 16, np.uint8)
    block[:] = 0xA5
    start = GUARD + (-(block.ctypes.data + GUARD)) % 16
    return block, block[start : start + count * size]


def emulate(kernel, inputs, grid, threadgroup, shapes, dtypes, template=()):
    library = build(kernel, [TYPES[x.dtype][0] for x in inputs], [TYPES[d][0] for d in dtypes], template)
    holders, pointers = [], []
    for x in inputs:
        values = raw(x)
        block, view = aligned(values.size, values.dtype)
        view[:] = np.frombuffer(values.tobytes(), np.uint8)
        holders.append(block)
        pointers.append(view.ctypes.data)
    outputs = []
    for shape, dtype in zip(shapes, dtypes, strict=True):
        block, view = aligned(int(np.prod(shape)), TYPES[dtype][1])
        outputs.append((block, view, shape, dtype))
        pointers.append(view.ctypes.data)
    buffers = (ctypes.c_void_p * len(pointers))(*pointers)
    library.run(buffers, (ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(*threadgroup))
    results = []
    for block, view, shape, dtype in outputs:
        start = view.ctypes.data - block.ctypes.data
        if (block[:start] != 0xA5).any() or (block[start + view.size :] != 0xA5).any():
            raise AssertionError(f"{kernel.name} wrote outside its output")
        values = mx.array(np.frombuffer(view.tobytes(), TYPES[dtype][1]).reshape(shape))
        results.append(values.view(mx.bfloat16) if dtype == mx.bfloat16 else values)
    return results

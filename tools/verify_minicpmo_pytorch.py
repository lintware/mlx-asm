#!/usr/bin/env python3
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM


GGUF_MAGIC = 0x46554747
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def pad32(buf: bytearray) -> None:
    rem = len(buf) % 32
    if rem:
        buf.extend(b"\x00" * (32 - rem))


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: str, kvs: list, tensors: list) -> None:
    hdr = bytearray()
    hdr.extend(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kvs)))
    for k, vt, val in kvs:
        hdr.extend(pack_str(k))
        hdr.extend(struct.pack("<I", vt))
        if vt == GGUF_TYPE_UINT32:
            hdr.extend(struct.pack("<I", int(val)))
        elif vt == GGUF_TYPE_FLOAT32:
            hdr.extend(struct.pack("<f", float(val)))
        elif vt == GGUF_TYPE_STRING:
            hdr.extend(pack_str(val))
        elif vt == GGUF_TYPE_ARRAY:
            et, items = val
            hdr.extend(struct.pack("<IQ", et, len(items)))
            for it in items:
                if et == GGUF_TYPE_STRING:
                    hdr.extend(pack_str(it))
                elif et == GGUF_TYPE_UINT32:
                    hdr.extend(struct.pack("<I", int(it)))
                elif et == GGUF_TYPE_FLOAT32:
                    hdr.extend(struct.pack("<f", float(it)))
    data_chunks = []
    offset = 0
    for name, arr, gtype in tensors:
        if gtype == GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        dims = list(reversed(arr.shape))
        hdr.extend(pack_str(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", gtype, offset))
        data_chunks.append(raw)
        offset += len(raw)
        rem = offset % 32
        if rem:
            pad = 32 - rem
            data_chunks.append(b"\x00" * pad)
            offset += pad
    pad32(hdr)
    with open(path, "wb") as f:
        f.write(hdr)
        for c in data_chunks:
            f.write(c)


def permute_v_heads_front(t: np.ndarray, hk: int, hv: int) -> np.ndarray:
    r = hv // hk
    rest = t.shape[1:]
    return t.reshape(hk, r, *rest).transpose(1, 0, *range(2, len(t.shape) + 1)).reshape(hv, *rest)


def cosine_and_max(a: np.ndarray, b: np.ndarray):
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    mx = float(np.max(np.abs(a64 - b64)))
    return cos, mx


def verify_llm(cli_path: str, shader_dir: str) -> None:
    torch.manual_seed(1234)
    vocab = 64
    D = 256
    n_layers = 4
    n_heads = 16
    n_kv_heads = 2
    head_dim = 256
    hk = 2
    hv = 4
    sd = 128
    ck = 4
    n_exp = 8
    topk = 2
    n_ff = 256

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=vocab,
        hidden_size=D,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        linear_num_key_heads=hk,
        linear_num_value_heads=hv,
        linear_key_head_dim=sd,
        linear_value_head_dim=sd,
        linear_conv_kernel_dim=ck,
        num_experts=n_exp,
        num_experts_per_tok=topk,
        moe_intermediate_size=n_ff,
        shared_expert_intermediate_size=n_ff,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    )
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "A_log" in name:
                p.uniform_(-2.0, 0.5)
            elif "norm.weight" in name and "linear_attn" in name:
                p.uniform_(0.8, 1.2)
            elif "norm.weight" in name:
                p.uniform_(-0.2, 0.2)
            else:
                p.normal_(0.0, 0.08)

    prompt_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        out_pf = model(input_ids=inp, use_cache=True)
        ref_pf = out_pf.logits[0, -1].numpy()
        next_tok = int(np.argmax(ref_pf))
        out_dec = model(input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                        past_key_values=out_pf.past_key_values, use_cache=True)
        ref_dec = out_dec.logits[0, -1].numpy()
        next_tok2 = int(np.argmax(ref_dec))

    tokens = [chr(33 + i) for i in range(vocab)]
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen35moe"),
        ("qwen35moe.block_count", GGUF_TYPE_UINT32, n_layers),
        ("qwen35moe.embedding_length", GGUF_TYPE_UINT32, D),
        ("qwen35moe.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("qwen35moe.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        ("qwen35moe.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv_heads),
        ("qwen35moe.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("qwen35moe.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen35moe.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen35moe.rope.dimension_count", GGUF_TYPE_UINT32, head_dim // 4),
        ("qwen35moe.context_length", GGUF_TYPE_UINT32, 256),
        ("qwen35moe.expert_count", GGUF_TYPE_UINT32, n_exp),
        ("qwen35moe.expert_used_count", GGUF_TYPE_UINT32, topk),
        ("qwen35moe.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("qwen35moe.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("qwen35moe.ssm.conv_kernel", GGUF_TYPE_UINT32, ck),
        ("qwen35moe.ssm.state_size", GGUF_TYPE_UINT32, sd),
        ("qwen35moe.ssm.group_count", GGUF_TYPE_UINT32, hk),
        ("qwen35moe.ssm.time_step_rank", GGUF_TYPE_UINT32, hv),
        ("qwen35moe.ssm.inner_size", GGUF_TYPE_UINT32, hv * sd),
        ("qwen35moe.full_attention_interval", GGUF_TYPE_UINT32, 4),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, 0),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 1),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, 2),
    ]

    sd_map = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    tensors = [
        ("token_embd.weight", sd_map["model.embed_tokens.weight"], GGML_TYPE_F32),
        ("output_norm.weight", sd_map["model.norm.weight"] + 1.0, GGML_TYPE_F32),
        ("output.weight", sd_map["lm_head.weight"], GGML_TYPE_F32),
    ]
    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors.append((f"blk.{l}.attn_norm.weight", sd_map[f"{p}.input_layernorm.weight"] + 1.0, GGML_TYPE_F32))
        tensors.append((f"blk.{l}.post_attention_norm.weight", sd_map[f"{p}.post_attention_layernorm.weight"] + 1.0, GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_gate_inp.weight", sd_map[f"{p}.mlp.gate.weight"], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_gate_inp_shexp.weight", sd_map[f"{p}.mlp.shared_expert_gate.weight"].reshape(-1), GGML_TYPE_F32))
        gu = sd_map[f"{p}.mlp.experts.gate_up_proj"]
        tensors.append((f"blk.{l}.ffn_gate_exps.weight", gu[:, :n_ff, :], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_up_exps.weight", gu[:, n_ff:, :], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_down_exps.weight", sd_map[f"{p}.mlp.experts.down_proj"], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_gate_shexp.weight", sd_map[f"{p}.mlp.shared_expert.gate_proj.weight"], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_up_shexp.weight", sd_map[f"{p}.mlp.shared_expert.up_proj.weight"], GGML_TYPE_F32))
        tensors.append((f"blk.{l}.ffn_down_shexp.weight", sd_map[f"{p}.mlp.shared_expert.down_proj.weight"], GGML_TYPE_F32))

        if (l + 1) % 4 != 0:
            qkv = sd_map[f"{p}.linear_attn.in_proj_qkv.weight"]
            kd = hk * sd
            q_w = qkv[:kd]
            k_w = qkv[kd : 2 * kd]
            v_w = permute_v_heads_front(qkv[2 * kd :].reshape(hv, sd, D), hk, hv).reshape(hv * sd, D)
            tensors.append((f"blk.{l}.attn_qkv.weight", np.concatenate([q_w, k_w, v_w], axis=0), GGML_TYPE_F32))

            z_w = permute_v_heads_front(sd_map[f"{p}.linear_attn.in_proj_z.weight"].reshape(hv, sd, D), hk, hv).reshape(hv * sd, D)
            tensors.append((f"blk.{l}.attn_gate.weight", z_w, GGML_TYPE_F32))

            a_w = permute_v_heads_front(sd_map[f"{p}.linear_attn.in_proj_a.weight"], hk, hv)
            b_w = permute_v_heads_front(sd_map[f"{p}.linear_attn.in_proj_b.weight"], hk, hv)
            tensors.append((f"blk.{l}.ssm_alpha.weight", a_w, GGML_TYPE_F32))
            tensors.append((f"blk.{l}.ssm_beta.weight", b_w, GGML_TYPE_F32))

            a_log = permute_v_heads_front(sd_map[f"{p}.linear_attn.A_log"], hk, hv)
            dt_b = permute_v_heads_front(sd_map[f"{p}.linear_attn.dt_bias"], hk, hv)
            tensors.append((f"blk.{l}.ssm_a", -np.exp(a_log), GGML_TYPE_F32))
            tensors.append((f"blk.{l}.ssm_dt.bias", dt_b, GGML_TYPE_F32))

            cw = sd_map[f"{p}.linear_attn.conv1d.weight"].squeeze(1)
            cw_v = permute_v_heads_front(cw[2 * kd :].reshape(hv, sd, ck), hk, hv).reshape(hv * sd, ck)
            cw_all = np.concatenate([cw[: 2 * kd], cw_v], axis=0)
            tensors.append((f"blk.{l}.ssm_conv1d.weight", cw_all, GGML_TYPE_F32))

            tensors.append((f"blk.{l}.ssm_norm.weight", sd_map[f"{p}.linear_attn.norm.weight"], GGML_TYPE_F32))
            out_w = sd_map[f"{p}.linear_attn.out_proj.weight"].reshape(D, hv, sd)
            out_w = permute_v_heads_front(out_w.transpose(1, 0, 2), hk, hv).transpose(1, 0, 2).reshape(D, hv * sd)
            tensors.append((f"blk.{l}.ssm_out.weight", out_w, GGML_TYPE_F32))
        else:
            tensors.append((f"blk.{l}.attn_q.weight", sd_map[f"{p}.self_attn.q_proj.weight"], GGML_TYPE_F32))
            tensors.append((f"blk.{l}.attn_k.weight", sd_map[f"{p}.self_attn.k_proj.weight"], GGML_TYPE_F32))
            tensors.append((f"blk.{l}.attn_v.weight", sd_map[f"{p}.self_attn.v_proj.weight"], GGML_TYPE_F32))
            tensors.append((f"blk.{l}.attn_output.weight", sd_map[f"{p}.self_attn.o_proj.weight"], GGML_TYPE_F32))
            tensors.append((f"blk.{l}.attn_q_norm.weight", sd_map[f"{p}.self_attn.q_norm.weight"] + 1.0, GGML_TYPE_F32))
            tensors.append((f"blk.{l}.attn_k_norm.weight", sd_map[f"{p}.self_attn.k_norm.weight"] + 1.0, GGML_TYPE_F32))

    with tempfile.TemporaryDirectory() as td:
        gpath = os.path.join(td, "qwen35moe_ref.gguf")
        write_gguf(gpath, kvs, tensors)
        prompt_str = "".join(tokens[i] for i in prompt_ids)
        prompt_str2 = prompt_str + tokens[next_tok]

        cpu_pf_bin = os.path.join(td, "cpu_pf.bin")
        subprocess.run([cli_path, "-m", gpath, "--cpu", "--raw", "-p", prompt_str,
                        "-n", "1", "--temp", "0", "--dump-logits", cpu_pf_bin],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        cpu_pf = np.fromfile(cpu_pf_bin, dtype=np.float32)

        cpu_dec_bin = os.path.join(td, "cpu_dec.bin")
        subprocess.run([cli_path, "-m", gpath, "--cpu", "--raw", "-p", prompt_str2,
                        "-n", "1", "--temp", "0", "--dump-logits", cpu_dec_bin],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        cpu_dec = np.fromfile(cpu_dec_bin, dtype=np.float32)

        c_pf, m_pf = cosine_and_max(cpu_pf, ref_pf)
        c_dc, m_dc = cosine_and_max(cpu_dec, ref_dec)
        print(f"PyTorch Qwen3_5MoeForCausalLM vs C11 CPU:")
        print(f"  16-tok prefill: cos={c_pf:.6f} max_err={m_pf:.6e} argmax={int(np.argmax(cpu_pf))} vs ref={next_tok}")
        print(f"  decode step 1 : cos={c_dc:.6f} max_err={m_dc:.6e} argmax={int(np.argmax(cpu_dec))} vs ref={next_tok2}")
        assert c_pf > 0.99999 and m_pf < 1e-3, f"CPU prefill mismatch: cos={c_pf} max={m_pf}"
        assert c_dc > 0.99999 and m_dc < 1e-3, f"CPU decode mismatch: cos={c_dc} max={m_dc}"
        assert int(np.argmax(cpu_pf)) == next_tok and int(np.argmax(cpu_dec)) == next_tok2

        if sys.platform == "darwin":
            for m4mode in ("off", "auto"):
                mtl_pf_bin = os.path.join(td, f"mtl_pf_{m4mode}.bin")
                mtl_dc_bin = os.path.join(td, f"mtl_dc_{m4mode}.bin")
                r1 = subprocess.run([cli_path, "-m", gpath, "--shader-dir", shader_dir,
                                     "--metal4", m4mode, "--raw", "-p", prompt_str,
                                     "-n", "1", "--temp", "0", "--dump-logits", mtl_pf_bin],
                                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                r2 = subprocess.run([cli_path, "-m", gpath, "--shader-dir", shader_dir,
                                     "--metal4", m4mode, "--raw", "-p", prompt_str,
                                     "-n", "2", "--temp", "0", "--dump-logits", mtl_dc_bin],
                                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                mtl_pf = np.fromfile(mtl_pf_bin, dtype=np.float32)
                mtl_dc = np.fromfile(mtl_dc_bin, dtype=np.float32)
                cp, mp = cosine_and_max(mtl_pf, ref_pf)
                cd, md = cosine_and_max(mtl_dc, ref_dec)
                hdr = r1.stderr.decode("utf-8", errors="ignore").splitlines()[0]
                print(f"PyTorch Qwen3_5MoeForCausalLM vs Metal (metal4={m4mode}): [{hdr}]")
                print(f"  16-tok prefill: cos={cp:.6f} max_err={mp:.6e} argmax={int(np.argmax(mtl_pf))} vs ref={next_tok}")
                print(f"  decode step 1 : cos={cd:.6f} max_err={md:.6e} argmax={int(np.argmax(mtl_dc))} vs ref={next_tok2}")
                assert cp > 0.9999 and mp < 5e-3, f"Metal prefill mismatch: cos={cp} max={mp}"
                assert cd > 0.9999 and md < 5e-3, f"Metal decode mismatch: cos={cd} max={md}"
                assert int(np.argmax(mtl_pf)) == next_tok and int(np.argmax(mtl_dc)) == next_tok2


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli_path = os.path.join(root, "build", "minicpmo-cli")
    shader_dir = os.path.join(root, "src", "metal")
    verify_llm(cli_path, shader_dir)
    print("PYTORCH PARITY VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

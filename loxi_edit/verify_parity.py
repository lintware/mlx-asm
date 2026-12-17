import argparse
import os
import sys
import numpy as np
import torch
import mlx.core as mx

from .metal_kernels import (
    adaln_modulate_metal,
    adaln_modulate_mlx,
    gated_residual_metal,
    rope_apply_metal,
    rope_apply_mlx,
    vae_rmsnorm_metal,
    vae_rmsnorm_silu_metal,
)
from .model import WanModel, build_loxi_rope_tables
from .vae import WanVAE


def report_diff(name, a, b):
    a_f = np.asarray(a, dtype=np.float32).reshape(-1)
    b_f = np.asarray(b, dtype=np.float32).reshape(-1)
    diff = np.abs(a_f - b_f)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = float(np.dot(a_f, b_f) / (np.linalg.norm(a_f) * np.linalg.norm(b_f) + 1e-12))
    print(f"[PARITY] {name:34s} max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} cos={cos:.6f}")
    return max_abs, mean_abs, cos


def test_metal_kernels():
    mx.random.seed(0)
    x = mx.random.normal((1, 128, 12, 128)).astype(mx.bfloat16)
    fr = mx.cos(mx.random.uniform(shape=(128, 64))).astype(mx.float32)
    fi = mx.sin(mx.random.uniform(shape=(128, 64))).astype(mx.float32)
    r_m = rope_apply_metal(x, fr, fi, out_dtype=mx.bfloat16)
    r_x = rope_apply_mlx(x, fr, fi, out_dtype=mx.bfloat16)
    mx.eval(r_m, r_x)
    m0, _, c0 = report_diff("metal_rope_vs_mlx", np.array(r_m.astype(mx.float32)), np.array(r_x.astype(mx.float32)))
    assert m0 < 1e-4 and c0 > 0.99999

    t = mx.random.normal((1, 64, 1536)).astype(mx.float32)
    sh = mx.random.normal((1, 1, 1536)).astype(mx.float32)
    sc = mx.random.normal((1, 1, 1536)).astype(mx.float32)
    a_m = adaln_modulate_metal(t, sh, sc, eps=1e-6, out_dtype=mx.bfloat16)
    a_x = adaln_modulate_mlx(t, sh, sc, eps=1e-6, out_dtype=mx.bfloat16)
    mx.eval(a_m, a_x)
    m1, _, c1 = report_diff("metal_adaln_vs_mlx", np.array(a_m.astype(mx.float32)), np.array(a_x.astype(mx.float32)))
    assert m1 < 1e-2 and c1 > 0.9999

    y = mx.random.normal((1, 64, 1536)).astype(mx.bfloat16)
    g = mx.random.normal((1, 1, 1536)).astype(mx.float32)
    gr_m = gated_residual_metal(t, y, g)
    gr_x = t + y.astype(mx.float32) * g
    mx.eval(gr_m, gr_x)
    m2, _, c2 = report_diff("metal_gated_res_vs_mlx", np.array(gr_m), np.array(gr_x))
    assert m2 < 1e-5 and c2 > 0.999999

    vx = mx.random.normal((1, 2, 16, 16, 96)).astype(mx.bfloat16)
    vg = mx.random.normal((96,)).astype(mx.bfloat16)
    vs_m = vae_rmsnorm_silu_metal(vx, vg)
    vxf = vx.astype(mx.float32)
    vnorm = mx.sqrt(mx.maximum(mx.sum(vxf * vxf, axis=-1, keepdims=True), 1e-24))
    vs_x = (vxf / vnorm * np.sqrt(96.0) * vg.astype(mx.float32))
    vs_x_silu = (vs_x / (1.0 + mx.exp(-vs_x))).astype(mx.bfloat16)
    vr_m = vae_rmsnorm_metal(vx, vg)
    mx.eval(vs_m, vs_x_silu, vr_m, vs_x)
    m3, _, c3 = report_diff("metal_vae_rms_silu_vs_mlx", np.array(vs_m.astype(mx.float32)), np.array(vs_x_silu.astype(mx.float32)))
    m4, _, c4 = report_diff("metal_vae_rms_vs_mlx", np.array(vr_m.astype(mx.float32)), np.array(vs_x.astype(mx.bfloat16).astype(mx.float32)))
    assert m3 < 5e-2 and c3 > 0.9999 and m4 < 5e-2 and c4 > 0.9999


def test_vae_parity(ckpt_dir):
    from .vae import VAE_MEAN, VAE_STD
    import torch.nn as tnn
    import torch.nn.functional as tF

    sd = torch.load(os.path.join(ckpt_dir, "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True)
    vae_mlx = WanVAE(z_dim=16, dtype=mx.float32, use_metal=True).load_pytorch_weights(os.path.join(ckpt_dir, "Wan2.1_VAE.pth"))
    mx.eval(vae_mlx.parameters())

    rng = np.random.default_rng(7)
    img = rng.uniform(-1.0, 1.0, size=(1, 1, 64, 64, 3)).astype(np.float32)
    vid = rng.uniform(-1.0, 1.0, size=(1, 4, 64, 64, 3)).astype(np.float32)

    vae_mlx.clear_cache()
    z0 = vae_mlx.encode_stream_chunk(mx.array(img))
    z1 = vae_mlx.encode_stream_chunk(mx.array(vid))
    z_all = mx.concatenate([z0, z1], axis=1)
    rec = vae_mlx.decode_stream_chunk(z_all)
    mx.eval(z0, z1, rec)

    assert z0.shape == (1, 1, 8, 8, 16)
    assert z1.shape == (1, 1, 8, 8, 16)
    assert rec.shape == (1, 5, 64, 64, 3)

    vae_nom = WanVAE(z_dim=16, dtype=mx.float32, use_metal=False).load_pytorch_weights(os.path.join(ckpt_dir, "Wan2.1_VAE.pth"))
    mx.eval(vae_nom.parameters())
    vae_nom.clear_cache()
    z0_n = vae_nom.encode_stream_chunk(mx.array(img))
    z1_n = vae_nom.encode_stream_chunk(mx.array(vid))
    rec_n = vae_nom.decode_stream_chunk(mx.concatenate([z0_n, z1_n], axis=1))
    mx.eval(z0_n, z1_n, rec_n)
    _, _, c_enc = report_diff("vae_enc_metal_vs_mlx_fp32", np.array(z1), np.array(z1_n))
    _, _, c_dec = report_diff("vae_dec_metal_vs_mlx_fp32", np.array(rec), np.array(rec_n))
    assert c_enc > 0.99999 and c_dec > 0.99999

    def pt_conv3d(x, w_key, b_key, stride=(1, 1, 1), pad=(1, 1, 1), cache=None):
        tp = 2 * pad[0]
        if cache is not None and tp > 0:
            x = torch.cat([cache, x], dim=2)
            tp -= cache.shape[2]
        x = tF.pad(x, (pad[2], pad[2], pad[1], pad[1], tp, 0))
        return tF.conv3d(x, sd[w_key], sd[b_key], stride=stride)

    x_pt = torch.from_numpy(img.transpose(0, 4, 1, 2, 3))
    c1_pt = pt_conv3d(x_pt, "encoder.conv1.weight", "encoder.conv1.bias", pad=(1, 1, 1))
    c1_mlx = vae_mlx.encoder.conv1(mx.array(img))
    mx.eval(c1_mlx)
    m_c1, _, c_c1 = report_diff("vae_conv1_mlx_vs_pytorch", np.array(c1_mlx).transpose(0, 4, 1, 2, 3), c1_pt.numpy())
    assert m_c1 < 1e-4 and c_c1 > 0.999999

    if hasattr(sys, "path"):
        ref_repo = os.environ.get("LOXI_REF_REPO")
        if ref_repo and os.path.isdir(ref_repo):
            import types

            if "loguru" not in sys.modules:
                lg = types.ModuleType("loguru")
                lg.logger = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
                sys.modules["loguru"] = lg
            for stub_name in ("imageio", "cv2", "torchvision"):
                if stub_name not in sys.modules:
                    sys.modules[stub_name] = types.ModuleType(stub_name)
            if "lightvae.utils" not in sys.modules:
                lv_utils = types.ModuleType("lightvae.utils")
                lv_utils.load_weights = lambda p, **k: torch.load(p, map_location="cpu", weights_only=True)
                sys.modules["lightvae.utils"] = lv_utils
            if "einops" not in sys.modules:
                ei = types.ModuleType("einops")

                def _rearrange(x, pattern, **axes):
                    p = pattern.replace(" ", "")
                    if p == "bcthw->(bt)chw":
                        b, c, t, h, w = x.shape
                        return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                    if p == "(bt)chw->bcthw":
                        t = axes["t"]
                        bt, c, h, w = x.shape
                        return x.reshape(bt // t, t, c, h, w).permute(0, 2, 1, 3, 4)
                    raise NotImplementedError(pattern)

                ei.rearrange = _rearrange
                ei.repeat = None
                sys.modules["einops"] = ei
            if ref_repo not in sys.path:
                sys.path.insert(0, ref_repo)
            from lightvae.vae import WanVAE as RefWanVAE

            ref_vae = RefWanVAE(vae_path=os.path.join(ckpt_dir, "Wan2.1_VAE.pth"), device="cpu", dtype=torch.float32, use_lightvae=False)
            ref_vae.model.eval()
            ref_vae.model.clear_cache()
            with torch.no_grad():
                x0_pt = torch.from_numpy(img.transpose(0, 4, 1, 2, 3))
                x1_pt = torch.from_numpy(vid.transpose(0, 4, 1, 2, 3))
                ref_vae.model._enc_conv_idx = [0]
                h0 = ref_vae.model.encoder(x0_pt, feat_cache=ref_vae.model._enc_feat_map, feat_idx=ref_vae.model._enc_conv_idx)
                mu0, _ = ref_vae.model.conv1(h0).chunk(2, dim=1)
                mu0 = (mu0 - ref_vae.scale[0].view(1, 16, 1, 1, 1)) * ref_vae.scale[1].view(1, 16, 1, 1, 1)
                ref_vae.model._enc_conv_idx = [0]
                h1 = ref_vae.model.encoder(x1_pt, feat_cache=ref_vae.model._enc_feat_map, feat_idx=ref_vae.model._enc_conv_idx)
                mu1, _ = ref_vae.model.conv1(h1).chunk(2, dim=1)
                mu1 = (mu1 - ref_vae.scale[0].view(1, 16, 1, 1, 1)) * ref_vae.scale[1].view(1, 16, 1, 1, 1)
                z_pt = torch.cat([mu0, mu1], dim=2)
                z_dec = z_pt / ref_vae.scale[1].view(1, 16, 1, 1, 1) + ref_vae.scale[0].view(1, 16, 1, 1, 1)
                xd = ref_vae.model.conv2(z_dec)
                decs = []
                for di in range(xd.shape[2]):
                    ref_vae.model._conv_idx = [0]
                    decs.append(ref_vae.model.decoder(xd[:, :, di : di + 1], feat_cache=ref_vae.model._feat_map, feat_idx=ref_vae.model._conv_idx))
                rec_pt = torch.cat(decs, dim=2).clamp(-1, 1)
            m_e0, _, c_e0 = report_diff("vae_enc_chunk0_mlx_vs_pt", np.array(z0).transpose(0, 4, 1, 2, 3), mu0.numpy())
            m_e1, _, c_e1 = report_diff("vae_enc_chunk1_mlx_vs_pt", np.array(z1).transpose(0, 4, 1, 2, 3), mu1.numpy())
            m_dc, _, c_dc = report_diff("vae_dec_stream_mlx_vs_pt", np.array(rec).transpose(0, 4, 1, 2, 3), rec_pt.numpy())
            assert c_e0 > 0.99999 and c_e1 > 0.99999 and c_dc > 0.99999


def test_dit_parity(ckpt_dir, context_path):
    height, width = 64, 64
    h_p, w_p = height // 16, width // 16
    frame_len = h_p * w_p
    ctx_np = np.load(context_path)["context"]

    model_m = WanModel.from_pretrained(os.path.join(ckpt_dir, "high_noise_model"), dtype=mx.float32, use_metal=True)
    model_m.fuse_qkv().precompute_context(mx.array(ctx_np))
    model_x = WanModel.from_pretrained(os.path.join(ckpt_dir, "high_noise_model"), dtype=mx.float32, use_metal=False)
    model_x.precompute_context(mx.array(ctx_np))
    mx.eval(model_m.parameters(), model_x.parameters())

    rng = np.random.default_rng(123)
    x0_np = rng.standard_normal((1, 5, height // 8, width // 8, 16)).astype(np.float32)
    x1_np = rng.standard_normal((1, 2, height // 8, width // 8, 16)).astype(np.float32)
    rope_tables = build_loxi_rope_tables(height, width, head_dim=128)

    kv_km = [mx.zeros((1, 12, frame_len * 8, 128), dtype=mx.float32) for _ in range(30)]
    kv_vm = [mx.zeros((1, 12, frame_len * 8, 128), dtype=mx.float32) for _ in range(30)]
    kv_kx = [mx.zeros((1, 12, frame_len * 8, 128), dtype=mx.float32) for _ in range(30)]
    kv_vx = [mx.zeros((1, 12, frame_len * 8, 128), dtype=mx.float32) for _ in range(30)]

    out0_m, kv_km, kv_vm = model_m(mx.array(x0_np), 1000.0, rope_tables[0], kv_km, kv_vm, 0)
    out0_x, kv_kx, kv_vx = model_x(mx.array(x0_np), 1000.0, rope_tables[0], kv_kx, kv_vx, 0)
    out1_m, kv_km, kv_vm = model_m(mx.array(x1_np), 937.5, rope_tables[2], kv_km, kv_vm, 2)
    out1_x, kv_kx, kv_vx = model_x(mx.array(x1_np), 937.5, rope_tables[2], kv_kx, kv_vx, 2)
    mx.eval(out0_m, out0_x, out1_m, out1_x)
    _, _, c0 = report_diff("dit_step0_metal_vs_mlx_fp32", np.array(out0_m), np.array(out0_x))
    _, _, c1 = report_diff("dit_step1_metal_vs_mlx_fp32", np.array(out1_m), np.array(out1_x))
    assert c0 > 0.99999 and c1 > 0.99999

    ref_repo = os.environ.get("LOXI_REF_REPO")
    if ref_repo and os.path.isdir(ref_repo):
        import types
        import torch.nn.functional as tF

        if "triton" not in sys.modules:
            triton_stub = types.ModuleType("triton")
            triton_stub.autotune = lambda *a, **k: (lambda fn: fn)
            triton_stub.jit = lambda fn: fn
            triton_stub.Config = lambda *a, **k: None
            triton_stub.cdiv = lambda a, b: (a + b - 1) // b
            tl_stub = types.ModuleType("triton.language")
            tl_stub.constexpr = int
            triton_stub.language = tl_stub
            sys.modules["triton"] = triton_stub
            sys.modules["triton.language"] = tl_stub
        if "einops" not in sys.modules:
            einops_stub = types.ModuleType("einops")
            einops_stub.repeat = None
            sys.modules["einops"] = einops_stub
        if "diffusers" not in sys.modules:
            diff_mod = types.ModuleType("diffusers")
            cfg_mod = types.ModuleType("diffusers.configuration_utils")
            cfg_mod.ConfigMixin = object
            cfg_mod.register_to_config = lambda fn: fn
            mdl_mod = types.ModuleType("diffusers.models")
            mu_mod = types.ModuleType("diffusers.models.modeling_utils")
            mu_mod.ModelMixin = torch.nn.Module
            sys.modules["diffusers"] = diff_mod
            sys.modules["diffusers.configuration_utils"] = cfg_mod
            sys.modules["diffusers.models"] = mdl_mod
            sys.modules["diffusers.models.modeling_utils"] = mu_mod
        if ref_repo not in sys.path:
            sys.path.insert(0, ref_repo)

        if "easydict" not in sys.modules:
            ed_mod = types.ModuleType("easydict")

            class _EasyDict(dict):
                def __getattr__(self, k):
                    return self[k]

                def __setattr__(self, k, v):
                    self[k] = v

            ed_mod.EasyDict = _EasyDict
            sys.modules["easydict"] = ed_mod
        if "wan" not in sys.modules:
            wan_pkg = types.ModuleType("wan")
            wan_pkg.__path__ = [os.path.join(ref_repo, "wan")]
            sys.modules["wan"] = wan_pkg
        if "wan.modules" not in sys.modules:
            wm_pkg = types.ModuleType("wan.modules")
            wm_pkg.__path__ = [os.path.join(ref_repo, "wan", "modules")]
            sys.modules["wan.modules"] = wm_pkg
        import json
        from safetensors.torch import load_file
        import wan.modules.model_loxiedit as ref_mod

        def pt_sdpa(q, k, v, **kwargs):
            qh = q.transpose(1, 2)
            kh = k.transpose(1, 2)
            vh = v.transpose(1, 2)
            return tF.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2)

        ref_mod.flash_attention = pt_sdpa
        ref_mod.USE_SAGEATTN = False

        with open(os.path.join(ckpt_dir, "high_noise_model", "config.json")) as f:
            cfg = json.load(f)
        pt_model = ref_mod.WanModel(
            model_type=cfg["model_type"],
            text_len=cfg["text_len"],
            in_dim=cfg["in_dim"],
            dim=cfg["dim"],
            ffn_dim=cfg["ffn_dim"],
            freq_dim=cfg["freq_dim"],
            text_dim=cfg.get("text_dim", 4096),
            out_dim=cfg["out_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            eps=cfg["eps"],
        ).float()
        sd = load_file(os.path.join(ckpt_dir, "high_noise_model", "diffusion_pytorch_model.safetensors"))
        pt_model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        pt_model.eval()

        c = 64
        freqs = pt_model.freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        freqs = torch.cat(
            [
                freqs[0][:6].view(6, 1, 1, -1).expand(6, h_p, w_p, -1),
                freqs[1][:h_p].view(1, h_p, 1, -1).expand(6, h_p, w_p, -1),
                freqs[2][:w_p].view(1, 1, w_p, -1).expand(6, h_p, w_p, -1),
            ],
            dim=-1,
        ).reshape(6 * frame_len, 1, -1)
        freqs_ref = freqs * pt_model.visual_id_freqs[1:2].view(1, 1, -1)
        freqs_img = freqs[:frame_len] * pt_model.visual_id_freqs[2:3].view(1, 1, -1)
        fk0 = torch.cat([freqs_img, freqs[: 2 * frame_len], freqs_ref[: 2 * frame_len]], dim=0)
        fq2 = torch.cat([freqs[2 * frame_len : 3 * frame_len], freqs_ref[2 * frame_len : 3 * frame_len]], dim=0)
        fk2 = torch.cat([freqs_img, freqs[: 3 * frame_len], freqs_ref[2 * frame_len : 3 * frame_len]], dim=0)

        kv_pt = {
            lid: {
                "k": torch.zeros((1, frame_len * 8, 12, 128), dtype=torch.float32),
                "v": torch.zeros((1, frame_len * 8, 12, 128), dtype=torch.float32),
            }
            for lid in range(30)
        }
        ctx_pt = torch.from_numpy(ctx_np).float()

        def patch_pt_block(mod):
            orig = mod.forward

            def wrapped(x, e, grid_sizes, freqs, context, kv_cache, start_idx):
                e_c = (mod.modulation + e).chunk(6, dim=1)
                y = mod.self_attn(mod.norm1(x) * (1 + e_c[1]) + e_c[0], grid_sizes, freqs, kv_cache, start_idx)
                x = x + y * e_c[2]
                x = x + mod.cross_attn(mod.norm3(x), context)
                y2 = mod.ffn(mod.norm2(x) * (1 + e_c[4]) + e_c[3])
                x = x + y2 * e_c[5]
                return x

            mod.forward = wrapped

        for blk in pt_model.blocks:
            patch_pt_block(blk)

        with torch.no_grad():
            o0_pt = pt_model(
                x=torch.from_numpy(x0_np.transpose(0, 4, 1, 2, 3)),
                t=torch.tensor([1000.0]),
                context=ctx_pt,
                start_idx=0,
                qk_freqs={"q": fk0, "k": fk0},
                kv_cache=kv_pt,
            )[0]
            o1_pt = pt_model(
                x=torch.from_numpy(x1_np.transpose(0, 4, 1, 2, 3)),
                t=torch.tensor([937.5]),
                context=ctx_pt,
                start_idx=2,
                qk_freqs={"q": fq2, "k": fk2},
                kv_cache=kv_pt,
            )[0]
        _, _, cp0 = report_diff("dit_step0_mlx_vs_pytorch_fp32", np.array(out0_m)[0].transpose(3, 0, 1, 2), o0_pt.numpy())
        _, _, cp1 = report_diff("dit_step1_mlx_vs_pytorch_fp32", np.array(out1_m)[0].transpose(3, 0, 1, 2), o1_pt.numpy())
        assert cp0 > 0.9999 and cp1 > 0.9999


def main():
    parser = argparse.ArgumentParser(description="Verify MLX Loxi-Edit parity")
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--context", type=str, default=None)
    args = parser.parse_args()
    ctx = args.context or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "replace.npz")
    test_metal_kernels()
    test_vae_parity(args.ckpt_dir)
    test_dit_parity(args.ckpt_dir, ctx)
    print("ALL PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()

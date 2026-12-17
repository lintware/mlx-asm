import sys
import numpy as np
import mlx.core as mx

if "/Users/hcserver/loxi-edit-port" not in sys.path:
    sys.path.insert(0, "/Users/hcserver/loxi-edit-port")
from loxi_edit.vae import WanVAE


def _map_hf_key(k):
    if k.startswith("quant_conv."):
        return k.replace("quant_conv.", "conv1.")
    if k.startswith("post_quant_conv."):
        return k.replace("post_quant_conv.", "conv2.")
    k = k.replace("encoder.conv_in.", "encoder.conv1.")
    k = k.replace("encoder.norm_out.", "encoder.head_norm.")
    k = k.replace("encoder.conv_out.", "encoder.head_conv.")
    k = k.replace("decoder.conv_in.", "decoder.conv1.")
    k = k.replace("decoder.norm_out.", "decoder.head_norm.")
    k = k.replace("decoder.conv_out.", "decoder.head_conv.")
    k = k.replace(".down_blocks.", ".downsamples.")
    k = k.replace(".mid_block.resnets.0.", ".middle.0.")
    k = k.replace(".mid_block.attentions.0.", ".middle.1.")
    k = k.replace(".mid_block.resnets.1.", ".middle.2.")
    k = k.replace(".conv_shortcut.", ".shortcut.")
    k = k.replace(".resample.1.", ".conv.")
    if ".up_blocks." in k:
        parts = k.split(".")
        ub_idx = int(parts[2])
        if parts[3] == "resnets":
            return f"decoder.upsamples.{ub_idx * 4 + int(parts[4])}." + ".".join(parts[5:])
        if parts[3] == "upsamplers":
            return f"decoder.upsamples.{ub_idx * 4 + 3}." + ".".join(parts[5:])
    return k


class MLXWanVAEWrapper:
    def __init__(self, safetensors_path, dtype=mx.float16):
        self.dtype = dtype
        self.vae = WanVAE(dtype=dtype, use_metal=True)
        sd_hf = mx.load(safetensors_path)
        mapped = {}
        for k, v in sd_hf.items():
            nk = _map_hf_key(k)
            arr = v
            if arr.ndim == 5:
                arr = arr.transpose(0, 2, 3, 4, 1)
            elif arr.ndim == 4:
                arr = arr.reshape(-1) if nk.endswith(".gamma") else arr.transpose(0, 2, 3, 1)
            elif arr.ndim == 3 and nk.endswith(".gamma"):
                arr = arr.reshape(-1)
            mapped[nk] = arr.astype(dtype)
        self.vae.load_weights(list(mapped.items()), strict=True)
        mx.eval(self.vae.parameters())

    def encode_bcthw(self, vid_np):
        x = mx.array(vid_np.transpose(0, 2, 3, 4, 1), dtype=self.dtype)
        t_len = x.shape[1]
        self.vae.clear_cache()
        parts = [self.vae.encode_stream_chunk(x[:, 0:1])]
        for i in range(1, t_len, 4):
            parts.append(self.vae.encode_stream_chunk(x[:, i : i + 4]))
        z = mx.concatenate(parts, axis=1)
        mx.eval(z)
        out = np.array(z.astype(mx.float32)).transpose(0, 4, 1, 2, 3)
        self.vae.clear_cache()
        del x, parts, z
        mx.clear_cache()
        return out

    def decode_bcthw(self, lat_np):
        z = mx.array(lat_np.transpose(0, 2, 3, 4, 1), dtype=self.dtype)
        self.vae.clear_cache()
        y = self.vae.decode_stream_chunk(z)
        mx.eval(y)
        out = np.array(y.astype(mx.float32)).transpose(0, 4, 1, 2, 3)
        self.vae.clear_cache()
        del z, y
        mx.clear_cache()
        return out

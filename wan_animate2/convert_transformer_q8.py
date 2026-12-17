import os, json, shutil, time
import mlx.core as mx
from huggingface_hub import hf_hub_download

REPO = 'Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers'
OUT_DIR = os.path.expanduser('~/wan-animate2-mlx/ckpt_mlx_q8')
TMP_DIR = os.path.expanduser('~/wan-animate2-mlx/tmp_dl')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

index_path = os.path.expanduser('~/wan-animate2-mlx/hf_model/transformer/diffusion_pytorch_model.safetensors.index.json')
shards = sorted(set(json.load(open(index_path))['weight_map'].values()))

new_weight_map = {}
for idx, shard in enumerate(shards, 1):
    out_path = os.path.join(OUT_DIR, shard)
    if os.path.exists(out_path):
        print(f'[{idx}/{len(shards)}] {shard} already converted, skipping', flush=True)
        continue
    t0 = time.time()
    print(f'[{idx}/{len(shards)}] Downloading {shard}...', flush=True)
    local_path = hf_hub_download(REPO, f'transformer/{shard}', local_dir=TMP_DIR)
    print(f'[{idx}/{len(shards)}] Downloaded in {time.time()-t0:.1f}s, quantizing to MLX 8-bit...', flush=True)
    t1 = time.time()
    weights = mx.load(local_path)
    out_weights = {}
    for k, v in weights.items():
        if k.startswith('blocks.') and k.endswith('.weight') and v.ndim == 2 and v.shape[1] % 64 == 0:
            w_q, scales, biases = mx.quantize(v.astype(mx.bfloat16), group_size=64, bits=8)
            base = k[:-7]
            out_weights[k] = w_q
            out_weights[base + '.scales'] = scales
            out_weights[base + '.biases'] = biases
            new_weight_map[k] = shard
            new_weight_map[base + '.scales'] = shard
            new_weight_map[base + '.biases'] = shard
        else:
            out_weights[k] = v.astype(mx.bfloat16) if v.dtype in (mx.float32, mx.float16, mx.bfloat16) else v
            new_weight_map[k] = shard
    mx.eval(out_weights)
    mx.save_safetensors(out_path, out_weights)
    del weights, out_weights
    os.remove(local_path)
    shutil.rmtree(os.path.join(TMP_DIR, '.cache'), ignore_errors=True)
    print(f'[{idx}/{len(shards)}] Saved {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB) in {time.time()-t1:.1f}s', flush=True)

with open(os.path.join(OUT_DIR, 'model.safetensors.index.json'), 'w') as f:
    json.dump({'weight_map': new_weight_map, 'quantization': {'bits': 8, 'group_size': 64}}, f, indent=2)
print('ALL SHARDS CONVERTED!', flush=True)

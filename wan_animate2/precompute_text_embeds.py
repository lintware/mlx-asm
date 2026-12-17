import os, shutil, time
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, UMT5EncoderModel

OUT_PATH = os.path.expanduser('~/wan-animate2-mlx/prompt_embeds.npz')
if os.path.exists(OUT_PATH):
    print('prompt_embeds.npz already exists', flush=True)
    raise SystemExit(0)

TMP_T5 = os.path.expanduser('~/wan-animate2-mlx/tmp_t5')
t0 = time.time()
print('Downloading UMT5-XXL text encoder...', flush=True)
snapshot_download(
    'Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers',
    local_dir=TMP_T5,
    allow_patterns=['text_encoder/*', 'tokenizer/*'],
)
print(f'Downloaded T5 in {time.time()-t0:.1f}s, encoding prompts...', flush=True)

tok = AutoTokenizer.from_pretrained(os.path.join(TMP_T5, 'tokenizer'))
enc = UMT5EncoderModel.from_pretrained(os.path.join(TMP_T5, 'text_encoder'), torch_dtype=torch.bfloat16)
enc.eval()

def encode(prompt):
    inp = tok([prompt], padding='max_length', max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors='pt')
    seq_len = int(inp.attention_mask.gt(0).sum().item())
    with torch.no_grad():
        h = enc(inp.input_ids, inp.attention_mask).last_hidden_state[0, :seq_len]
    out = torch.zeros(512, h.shape[1], dtype=torch.bfloat16)
    out[:seq_len] = h
    return out.float().numpy()

prompt_embeds = encode('A man speaking on stage during a keynote presentation, natural lighting, realistic face and expressions, high quality.')
prompt_ref_embeds = encode('A man speaking on stage during a keynote presentation.')
np.savez(OUT_PATH, prompt_embeds=prompt_embeds, prompt_ref_embeds=prompt_ref_embeds)
del enc
shutil.rmtree(TMP_T5, ignore_errors=True)
print(f'Saved {OUT_PATH} and cleaned up T5!', flush=True)

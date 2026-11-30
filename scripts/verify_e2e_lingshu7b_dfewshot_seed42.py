"""R34 最終: D_fewshot 500 張 with EXACT same seed=42 樣本 as CURE/A_baseline.
   Common 500 張 (n=500), full McNemar.
"""
import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import sys
sys.path.insert(0, 'src')
import time, re, json
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from cxrxvlm.inference.preprocess import load_image_unicode_safe
from datetime import datetime

REPO = Path('C:<LOCAL_PATH>研究資產/CXRxVLM')
IMG_DIR = REPO / 'data' / 'vindrcxr' / 'vinbigdata-cxr-ad-coco' / 'images' / 'train'
df = pd.read_csv(REPO / 'data' / 'vinbigdata' / 'train.csv')
img_labels = {}
for img_id, g in df.groupby('image_id'):
    img_labels[str(img_id)] = 0 if (g['class_name'] == 'No finding').all() else 1
normals = [k for k, v in img_labels.items() if v == 0]
abnormals = [k for k, v in img_labels.items() if v == 1]
rng = np.random.RandomState(42)
samples = [(IMG_DIR / f"{normals[i]}.jpg", 0) for i in rng.choice(len(normals), 250, replace=False)] + \
          [(IMG_DIR / f"{abnormals[i]}.jpg", 1) for i in rng.choice(len(abnormals), 250, replace=False)]
print(f'samples: {len(samples)} (n=500, seed=42)')

print('Loading Lingshu-7B...', flush=True)
t0 = time.time()
model = Qwen2_5_VLForConditionalGeneration.from_pretrained('lingshu-medical-mllm/Lingshu-7B', dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa').eval()
processor = AutoProcessor.from_pretrained('lingshu-medical-mllm/Lingshu-7B')
print(f'Loaded {time.time()-t0:.1f}s | VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB', flush=True)

PROMPT = '''You are a radiologist. Examples:
Normal: {"is_normal": true, "findings": []}
Abnormal (e.g., cardiomegaly): {"is_normal": false, "findings": [{"name": "cardiomegaly", "box": [200, 250, 500, 600]}]}
Now analyze this chest X-ray. Output JSON only.'''

def parse_lingshu(text):
    text_clean = text.split('assistant\n')[-1] if 'assistant\n' in text else text
    text_clean = text_clean.strip()
    m = re.search(r'\{[\s\S]*\}', text_clean)
    if not m: return None, []
    try:
        d = json.loads(m.group())
        return bool(d.get('is_normal', False)), d.get('findings', []) or []
    except: return None, []

per_image = []
t0 = time.time()
out_dir = REPO / 'results' / 'e2e_500_lingshu7b_dfewshot_seed42' / datetime.now().strftime('%Y%m%d_%H%M%S')
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / 'per_image.jsonl'
out_file.write_text('')
print(f'Output: {out_dir}', flush=True)

for i, (img_path, gt) in enumerate(samples):
    rec = {'image': img_path.name, 'gt': gt}
    try:
        if not img_path.exists():
            for ext in ['.png', '.jpeg', '.PNG']:
                p = img_path.with_suffix(ext)
                if p.exists(): img_path = p; break
        img = load_image_unicode_safe(img_path)
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': PROMPT}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt').to(model.device)
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=500)
        elapsed = time.time() - t1
        resp = processor.batch_decode(out, skip_special_tokens=True)[0]
        is_normal, findings = parse_lingshu(resp)
        n_boxes = len(findings) if is_normal is False else 0
        if is_normal is True: n_boxes = 0
        rec.update({'elapsed_ms': round(elapsed*1000, 1), 'is_normal': is_normal, 'n_bbox': n_boxes, 'findings': findings[:5], 'raw_text': resp[:300], 'correct': (n_boxes > 0) == (gt == 1)})
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {str(e)[:200]}'
    per_image.append(rec)
    with open(out_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    if (i+1) % 50 == 0:
        print(f'  {i+1}/{len(samples)} | elapsed {time.time()-t0:.0f}s', flush=True)

# Compute metrics
norm_cases = [r for r in per_image if r.get('gt')==0 and 'error' not in r]
abn_cases = [r for r in per_image if r.get('gt')==1 and 'error' not in r]
n_pct = 100*sum(1 for r in norm_cases if r.get('n_bbox',-1)==0)/max(1,len(norm_cases))
a_pct = 100*sum(1 for r in abn_cases if r.get('n_bbox',0)>0)/max(1,len(abn_cases))
score = (n_pct + a_pct) / 2
from math import sqrt
def wilson(p, n, z=1.96):
    denom = 1 + z**2/n; center = (p + z**2/(2*n))/denom
    spread = z*sqrt(p*(1-p)/n + z**2/(4*n**2))/denom
    return max(0,center-spread), min(1,center+spread)
lo_n, hi_n = wilson(n_pct/100, len(norm_cases))
lo_a, hi_a = wilson(a_pct/100, len(abn_cases))
lo_s, hi_s = wilson(score/100, len(norm_cases))
summary = {
    'config': 'lingshu-7b_D_fewshot_prompt (R34 prompt-tuned, seed=42 fixed)',
    'model': 'lingshu-medical-mllm/Lingshu-7B',
    'seed': 42, 'n_total': 500, 'n_normal': 250, 'n_abnormal': 250,
    'n_errors': sum(1 for r in per_image if 'error' in r),
    'norm_no_bbox_pct': n_pct, 'norm_no_bbox_ci': [round(lo_n*100,2), round(hi_n*100,2)],
    'abn_with_bbox_pct': a_pct, 'abn_with_bbox_ci': [round(lo_a*100,2), round(hi_a*100,2)],
    'structural_score': score, 'structural_score_ci': [round(lo_s*100,2), round(hi_s*100,2)],
    'elapsed_s': time.time() - t0,
}
(out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(f'\n=== Lingshu-7B D_fewshot (seed=42 fixed, n=500) ===', flush=True)
print(f'  NORM={n_pct:.1f}% CI {summary["norm_no_bbox_ci"]}', flush=True)
print(f'  ABN={a_pct:.1f}% CI {summary["abn_with_bbox_ci"]}', flush=True)
print(f'  STRUCT={score:.1f}% CI {summary["structural_score_ci"]}', flush=True)
print(f'  Elapsed: {summary["elapsed_s"]:.0f}s | Output: {out_dir}', flush=True)
print(f'\nReference: CURE 500 張 seed=42 STRUCT=78.0% [74.2, 81.4]', flush=True)

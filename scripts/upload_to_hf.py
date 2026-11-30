"""Upload all R34 figures to HF dataset for permanent hosting.

目標 repo 由環境變數決定，避免把個人帳號寫死在公開樹裡 /
Target repo comes from an env var so no personal handle is hard-coded here:
    HF_FIGURES_REPO_ID=LawrenceBai/cxrxvlm-figures python scripts/upload_to_hf.py
"""
from huggingface_hub import HfApi
from pathlib import Path
import os

api = HfApi()
repo_id = os.environ.get("HF_FIGURES_REPO_ID", "LawrenceBai/cxrxvlm-figures")

# List current
files = api.list_repo_files(repo_id=repo_id, repo_type='dataset')
print(f'Current {len(files)} files in dataset')

# Upload all PNG from docs/r34_figures/
uploaded = 0
for f in Path('docs/r34_figures').rglob('*.png'):
    rel = f.relative_to('docs/r34_figures')
    path_in_repo = str(rel).replace(os.sep, '/')
    api.upload_file(
        path_or_fileobj=str(f),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type='dataset',
        commit_message=f'Upload R34 {rel.name}'
    )
    uploaded += 1
    print(f'  uploaded: {path_in_repo}')

print(f'\n=== Uploaded {uploaded} PNGs ===')
files2 = api.list_repo_files(repo_id=repo_id, repo_type='dataset')
print(f'\nDataset now has {len(files2)} files')
for f in sorted(files2):
    print(f'  {f}')

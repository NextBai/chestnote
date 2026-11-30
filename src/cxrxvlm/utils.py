"""CXRxVLM 共用工具 (Ponytail: 極簡, 只放跨腳本共用邏輯)。"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """固定 random/python/numpy/torch seed, 保障訓練+eval 可重現 (發表級要求)。

    ponytail: CUDA nondeterministic kernel 仍可能在極少數 op 漂移, 但 DataLoader
    shuffle/dropout/prompt_diversify 模板選擇會固定, 滿足論文重現門檻。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

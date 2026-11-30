"""CXRxVLM 共用工具 (隨地部署版)。"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """固定 random/python/numpy/torch seed, 保障推論可重現。

    ponytail: CUDA nondeterministic kernel 仍可能在極少數 op 漂移,
    但 greedy generation + dropout 關閉時此 seed 即可固定產出。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

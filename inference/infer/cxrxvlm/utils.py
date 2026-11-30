"""CXRxVLM 共用工具 (隨地部署版)。"""
from __future__ import annotations

import random

import numpy as np
import torch

# R30 production: gate linear probe (Linear 768→1) 走 TF32 Tensor Core,
# 對 768x1 matmul 帶來 ~5x 加速,sigmoid 精度仍維持 4 位有效數字。
# CURE 4-bit QLoRA 已是 NF4 路徑,matmul precision 不影響它 (bitsandbytes 內部管)。
torch.set_float32_matmul_precision("high")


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

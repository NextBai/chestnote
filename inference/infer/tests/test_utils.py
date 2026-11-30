"""Tests for cxrxvlm.utils — set_seed."""
from __future__ import annotations

import random

import numpy as np
import torch

from cxrxvlm.utils import set_seed


class TestSetSeed:
    def test_python_random_seeded(self):
        set_seed(123)
        a = random.random()
        set_seed(123)
        b = random.random()
        assert a == b

    def test_numpy_seeded(self):
        set_seed(123)
        a = np.random.rand()
        set_seed(123)
        b = np.random.rand()
        assert a == b

    def test_torch_seeded(self):
        set_seed(123)
        a = torch.rand(1).item()
        set_seed(123)
        b = torch.rand(1).item()
        assert a == b

    def test_different_seeds_differ(self):
        set_seed(1)
        a = random.random()
        set_seed(2)
        b = random.random()
        assert a != b

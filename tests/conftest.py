from __future__ import annotations

from pathlib import Path

import pytest

from capacity_planner import Deployment, get_gpu, get_quant, load_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def llama8b_h100() -> Deployment:
    return Deployment(load_model("llama-3.1-8b"), get_gpu("H100-SXM"), get_quant("bf16"), 2, 1)

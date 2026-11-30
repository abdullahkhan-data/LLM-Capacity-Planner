"""Cross-checks against published, citable figures.

Every test cites its source. Tolerances reflect how the source rounds.
These validate memory and parameter math only; latency predictions are not
validated against measurements yet (see docs/validation.md).
"""

from __future__ import annotations

import pytest

from capacity_planner import get_quant, kv_bytes_per_token, load_model, param_breakdown, weight_bytes
from capacity_planner.gpus import GIB


@pytest.mark.parametrize(
    ("model", "tokens", "published_gib"),
    [
        # Hugging Face blog "Llama 3.1 - 405B, 70B & 8B with multilinguality and long context",
        # section "Inference Memory Requirements", KV cache (FP16) table:
        # https://huggingface.co/blog/llama31
        # The table labels values "GB" but they equal GiB with 1k = 1,024 and 16k/128k = 16,000/128,000.
        ("llama-3.1-8b", 1024, 0.125),
        ("llama-3.1-8b", 16_000, 1.95),
        ("llama-3.1-8b", 128_000, 15.62),
        ("llama-3.3-70b", 1024, 0.313),
        ("llama-3.3-70b", 16_000, 4.88),
        ("llama-3.3-70b", 128_000, 39.06),
    ],
)
def test_llama31_kv_cache_matches_hf_blog(model: str, tokens: int, published_gib: float) -> None:
    ours = kv_bytes_per_token(load_model(model), 2) * tokens / GIB
    assert ours == pytest.approx(published_gib, abs=0.006)


@pytest.mark.parametrize(
    ("model", "quant", "published_gb"),
    [
        # Same blog, "Weights" table: 8B FP16 16 GB / FP8 8 GB, 70B FP16 140 GB / FP8 70 GB.
        # The blog rounds to parameter count x bytes, so allow 3%.
        ("llama-3.1-8b", "bf16", 16),
        ("llama-3.1-8b", "fp8", 8),
        ("llama-3.3-70b", "bf16", 140),
        ("llama-3.3-70b", "fp8", 70),
    ],
)
def test_llama31_weights_match_hf_blog(model: str, quant: str, published_gb: float) -> None:
    spec = load_model(model)
    w = weight_bytes(spec, get_quant(quant))
    # The blog multiplies every parameter by the quantized width. We keep the embedding and LM
    # head in 16-bit (as vLLM FP8 checkpoints do), so remove that extra byte before comparing.
    extra = (w.embedding + w.lm_head) / 2 if quant == "fp8" else 0.0
    assert (w.total - extra) / 1e9 == pytest.approx(published_gb, rel=0.03)


def test_deepseek_v2_paper_mla_cache_formula() -> None:
    # DeepSeek-V2 paper (arXiv:2405.04434), Table 1: MLA caches (d_c + d_h^R) * l elements per
    # token, which with d_c = 4 d_h and d_h^R = d_h / 2 is (9/2) d_h * l. DeepSeek-V3 keeps the
    # same MLA shape (arXiv:2412.19437, section 4.2): d_h = 128, l = 61.
    spec = load_model("deepseek-v3")
    elements = kv_bytes_per_token(spec, 1)
    assert spec.kv_lora_rank == 4 * 128
    assert spec.qk_rope_head_dim == 128 // 2
    assert elements == int(4.5 * 128 * 61)


def test_deepseek_v3_report_total_and_active_params() -> None:
    # DeepSeek-V3 technical report (arXiv:2412.19437), abstract: "671B total parameters with 37B
    # activated for each token". The HF checkpoint adds a 14B multi-token-prediction module that
    # is not used for normal decoding and is excluded here.
    p = param_breakdown(load_model("deepseek-v3"))
    assert p.total / 1e9 == pytest.approx(671, rel=0.005)
    assert p.active / 1e9 == pytest.approx(37, rel=0.02)


def test_mixtral_paper_params() -> None:
    # Mixtral of Experts (arXiv:2401.04088), section 2: "each token has access to 47B parameters,
    # but only uses 13B active parameters during inference".
    p = param_breakdown(load_model("mixtral-8x7b"))
    assert p.total / 1e9 == pytest.approx(47, rel=0.01)
    assert p.active / 1e9 == pytest.approx(13, rel=0.01)


def test_qwen3_moe_model_card_params() -> None:
    # Qwen/Qwen3-30B-A3B model card: "Number of Parameters: 30.5B in total and 3.3B activated".
    # https://huggingface.co/Qwen/Qwen3-30B-A3B
    p = param_breakdown(load_model("qwen3-30b-a3b"))
    assert p.total / 1e9 == pytest.approx(30.5, abs=0.05)
    assert p.active / 1e9 == pytest.approx(3.3, abs=0.06)


def test_gpt_oss_20b_model_card() -> None:
    # openai/gpt-oss-20b model card: "21B parameters with 3.6B active parameters" and, with
    # MXFP4 MoE weights, the model can "run within 16GB of memory".
    # https://huggingface.co/openai/gpt-oss-20b
    # The 3.6B active figure excludes the embedding table (our active count minus embeddings).
    spec = load_model("gpt-oss-20b")
    p = param_breakdown(spec)
    assert p.total / 1e9 == pytest.approx(21, rel=0.01)
    assert (p.active - p.embedding) / 1e9 == pytest.approx(3.6, rel=0.01)
    assert weight_bytes(spec, get_quant("mxfp4")).total < 16e9


@pytest.mark.parametrize(
    ("model", "published_b"),
    [
        # Parameter counts shown on the Hugging Face model pages ("Model size").
        ("llama-3.1-8b", 8.03),  # https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
        ("llama-3.3-70b", 70.6),  # https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct
        ("qwen2.5-7b", 7.62),  # https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
        ("qwen2.5-72b", 72.7),  # https://huggingface.co/Qwen/Qwen2.5-72B-Instruct
        ("phi-4", 14.7),  # https://huggingface.co/microsoft/phi-4
        ("gemma-2-9b", 9.24),  # https://huggingface.co/google/gemma-2-9b-it
    ],
)
def test_hf_model_page_param_counts(model: str, published_b: float) -> None:
    assert param_breakdown(load_model(model)).total / 1e9 == pytest.approx(published_b, rel=0.006)

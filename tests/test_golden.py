"""Golden tests: values checked by hand from the published config.json fields.

Each expected number is derived in the comment next to it so a reviewer can
verify it with a calculator.
"""

from __future__ import annotations

import pytest

from capacity_planner import (
    get_quant,
    kv_bytes_per_sequence,
    kv_bytes_per_token,
    load_model,
    param_breakdown,
    weight_bytes,
)
from capacity_planner.perf import prefill_flops


def test_llama31_8b_kv_bytes_per_token_bf16() -> None:
    # 32 layers x 8 KV heads x 128 head_dim x 2 (K and V) x 2 bytes = 131,072
    assert kv_bytes_per_token(load_model("llama-3.1-8b"), 2) == 131_072


def test_llama31_8b_kv_fp8_and_tp_sharding() -> None:
    spec = load_model("llama-3.1-8b")
    assert kv_bytes_per_token(spec, 1) == 65_536  # fp8 halves it
    assert kv_bytes_per_token(spec, 2, tp=2) == 65_536  # 4 KV heads per rank
    assert kv_bytes_per_token(spec, 2, tp=8) == 16_384  # 1 KV head per rank
    # tp=16 > 8 KV heads: vLLM replicates, so each rank still holds one head.
    assert kv_bytes_per_token(spec, 2, tp=16) == 16_384


def test_llama33_70b_kv_bytes_per_token() -> None:
    # 80 layers x 8 x 128 x 2 x 2 bytes = 327,680
    assert kv_bytes_per_token(load_model("llama-3.3-70b"), 2) == 327_680


def test_deepseek_v3_mla_kv_bytes_per_token() -> None:
    # MLA caches the latent (kv_lora_rank=512) plus the RoPE key (64) per layer:
    # 61 layers x (512 + 64) x 2 bytes = 70,272 bytes; replicated on every TP rank.
    spec = load_model("deepseek-v3")
    assert kv_bytes_per_token(spec, 2) == 70_272
    assert kv_bytes_per_token(spec, 2, tp=8) == 70_272
    assert kv_bytes_per_token(spec, 1) == 35_136


def test_gemma2_hybrid_kv_per_sequence() -> None:
    # 42 layers, 21 sliding (window 4096) + 21 global, 8 KV heads x 256 dim.
    # Per layer per token: 2 x 8 x 256 x 2 bytes = 8,192 B. At ctx 8192, block 16:
    # global: 21 x 512 blocks; sliding: 21 x min(512, 4096/16 + 1 = 257) blocks.
    # (21 x 512 + 21 x 257) x 16 x 8,192 = 2,116,681,728 B.
    spec = load_model("gemma-2-9b")
    assert kv_bytes_per_sequence(spec, 8192, 2, 1, 16) == 2_116_681_728
    # Below the window the cache is identical to full attention: 42 x 64 blocks x 16 x 8192.
    assert kv_bytes_per_sequence(spec, 1024, 2, 1, 16) == 42 * 64 * 16 * 8192


@pytest.mark.parametrize(
    ("model", "total", "active"),
    [
        # Llama-3.1-8B: embed 128256x4096 (x2 untied) + 32 x (attn 41,943,040 + mlp 176,160,768
        # + norms 8,192) + final norm 4,096 = 8,030,261,248
        ("llama-3.1-8b", 8_030_261_248, 8_030_261_248),
        # Llama-3.3-70B: 2 x 1,050,673,152 + 80 x 855,654,400 + 8,192 = 70,553,706,496
        ("llama-3.3-70b", 70_553_706_496, 70_553_706_496),
        # Mixtral-8x7B: 2 x 131,072,000 + 32 x (41,943,040 + 8 x 176,160,768 + router 32,768
        # + norms 8,192) + 4,096 = 46,702,792,704; active uses 2 of 8 experts.
        ("mixtral-8x7b", 46_702_792_704, 12_879_925_248),
    ],
)
def test_parameter_counts(model: str, total: int, active: int) -> None:
    p = param_breakdown(load_model(model))
    assert p.total == total
    assert p.active == active


def test_70b_int4_awq_weight_bytes() -> None:
    # Quantized linear weights: 80 x (150,994,944 attn + 704,643,072 mlp) = 68,451,041,280
    # at 4 + (16 + 4)/128 = 4.15625 bits -> 35,562,455,040 B.
    # Embedding + LM head + norms stay 16-bit: 2,102,665,216 params x 2 = 4,205,330,432 B.
    # Total 39,767,785,472 B (39.77 GB).
    assert get_quant("awq").bits_per_weight == 4.15625
    assert weight_bytes(load_model("llama-3.3-70b"), get_quant("awq")).total == 39_767_785_472


def test_8b_bf16_weight_bytes_is_two_bytes_per_param() -> None:
    assert weight_bytes(load_model("llama-3.1-8b"), get_quant("bf16")).total == 2 * 8_030_261_248


def test_mxfp4_applies_to_experts_only() -> None:
    spec = load_model("gpt-oss-20b")
    p = param_breakdown(spec)
    expected = p.routed_experts * 4.25 / 8 + (p.total - p.routed_experts) * 2
    assert weight_bytes(spec, get_quant("mxfp4")).total == pytest.approx(expected, rel=1e-15)


def test_prefill_flops_llama8b() -> None:
    # 2 x compute_params x P + attention 2 x 32 heads x (128 + 128) x 32 layers x P(P+1)/2
    spec = load_model("llama-3.1-8b")
    p = param_breakdown(spec)
    assert p.compute_params == p.total - p.embedding  # untied: LM head matmul counted once
    prompt = 1000
    attn = 2 * 32 * 256 * 32 * prompt * (prompt + 1) / 2
    assert prefill_flops(spec, prompt) == pytest.approx(2 * p.compute_params * prompt + attn, rel=1e-12)


def test_deepseek_v3_parameter_count_by_hand() -> None:
    h, heads, layers, moe_layers = 7168, 128, 61, 58
    attn = (
        h * 1536  # q_a_proj
        + 1536 * heads * (128 + 64)  # q_b_proj (nope + rope)
        + h * (512 + 64)  # kv_a_proj_with_mqa (latent + rope key)
        + 512 * heads * (128 + 128)  # kv_b_proj (k_nope + v)
        + heads * 128 * h  # o_proj
    )
    expert = 3 * h * 2048
    router = 256 * h
    dense_mlp = 3 * 3 * h * 18432  # first_k_dense_replace = 3
    norms = layers * (2 * h + 1536 + 512) + h
    embed = 2 * 129280 * h  # untied embedding + LM head
    total = layers * attn + moe_layers * (256 * expert + expert + router) + dense_mlp + norms + embed
    active = layers * attn + moe_layers * (8 * expert + expert + router) + dense_mlp + norms + embed
    p = param_breakdown(load_model("deepseek-v3"))
    assert (p.total, p.active) == (total, active)
    assert (total, active) == (671_026_404_352, 37_552_282_624)

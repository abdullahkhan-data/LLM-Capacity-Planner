from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capacity_planner import (
    Deployment,
    Efficiency,
    PlannerError,
    SloTarget,
    cost_per_million,
    get_gpu,
    get_quant,
    load_model,
    perf_point,
    solve_slo,
)
from capacity_planner.perf import decode_step_time, prefill_time


def test_efficiency_validation() -> None:
    with pytest.raises(PlannerError):
        Efficiency(0.0, 0.5)
    with pytest.raises(PlannerError):
        Efficiency(0.5, 1.5)


def test_single_user_decode_is_weight_bandwidth_bound(llama8b_h100: Deployment) -> None:
    # One decode step must stream all non-embedding weights: ~15.0 GB / (3.35 TB/s x 0.7).
    eff = Efficiency(0.5, 0.7)
    step = decode_step_time(llama8b_h100, 1, 1, eff)
    weights = llama8b_h100.weights.total - llama8b_h100.weights.embedding
    kv = 131_072  # one token of KV
    assert step.bound == "memory"
    assert step.seconds == pytest.approx((weights + kv) / (3.35e12 * 0.7), rel=1e-12)


def test_prefill_is_compute_bound(llama8b_h100: Deployment) -> None:
    pre = prefill_time(llama8b_h100, 2048, Efficiency())
    assert pre.bound == "compute"
    assert pre.compute_s > pre.memory_s


def test_large_batch_decode_turns_compute_bound() -> None:
    dep = Deployment(load_model("llama-3.1-8b"), get_gpu("T4"), get_quant("awq"), 1, 1)
    assert decode_step_time(dep, 512, 16, Efficiency()).bound == "compute"


def test_single_user_has_no_queueing(llama8b_h100: Deployment) -> None:
    pt = perf_point(llama8b_h100, 1024, 256, 1)
    assert pt.ttft_s == pt.prefill.seconds
    assert pt.itl_s == pt.decode.seconds
    assert pt.round_s == pytest.approx(pt.prefill.seconds + 256 * pt.decode.seconds)
    assert pt.e2e_latency_s == pytest.approx(pt.ttft_s + 255 * pt.itl_s)
    assert pt.per_user_tokens_per_s == pytest.approx(1 / pt.itl_s)
    assert pt.total_tokens_per_s == pytest.approx(pt.output_tokens_per_s * (1024 + 256) / 256)


def test_perf_point_validation(llama8b_h100: Deployment) -> None:
    with pytest.raises(PlannerError):
        perf_point(llama8b_h100, 0, 10, 1)


def test_tensor_parallel_speeds_up_decode() -> None:
    spec = load_model("llama-3.3-70b")
    one = Deployment(spec, get_gpu("H100-SXM"), get_quant("fp8"), 2, 2)
    four = Deployment(spec, get_gpu("H100-SXM"), get_quant("fp8"), 2, 4)
    assert perf_point(four, 512, 128, 8).itl_s < perf_point(one, 512, 128, 8).itl_s


def test_moe_reads_fewer_weights_at_batch_one() -> None:
    moe = Deployment(load_model("qwen3-30b-a3b"), get_gpu("H100-SXM"), get_quant("bf16"), 2, 1)
    eff = Efficiency()
    bs1 = decode_step_time(moe, 1, 128, eff)
    bs256 = decode_step_time(moe, 256, 128, eff)
    # 8 of 128 experts at batch 1; nearly all experts at batch 256.
    assert bs1.memory_s < 0.25 * bs256.memory_s


def test_cost_per_million() -> None:
    # $2/GPU-hour x 2 GPUs over 1,000 tok/s = 3.6M tokens/hour -> $1.111 per 1M tokens.
    assert cost_per_million(2.0, 2, 1000.0) == pytest.approx(4 / 3.6)
    assert math.isinf(cost_per_million(1.0, 1, 0.0))
    with pytest.raises(PlannerError):
        cost_per_million(-1.0, 1, 10.0)


@given(st.integers(1, 255), st.integers(1, 255), st.integers(64, 4096), st.integers(16, 1024))
@settings(max_examples=150, deadline=None)
def test_latency_monotonic_in_concurrency(a: int, b: int, prompt: int, output: int) -> None:
    dep = Deployment(load_model("llama-3.1-8b"), get_gpu("L40S"), get_quant("fp8"), 1, 1)
    lo, hi = sorted((a, b))
    p_lo = perf_point(dep, prompt, output, lo)
    p_hi = perf_point(dep, prompt, output, hi)
    assert p_hi.itl_s >= p_lo.itl_s
    assert p_hi.ttft_s >= p_lo.ttft_s
    assert p_hi.output_tokens_per_s >= p_lo.output_tokens_per_s * (1 - 1e-12)


@given(st.floats(0.05, 1.0), st.floats(0.05, 1.0), st.floats(0.05, 1.0))
@settings(max_examples=100, deadline=None)
def test_higher_efficiency_never_slower(mfu: float, mbu: float, bump: float) -> None:
    dep = Deployment(load_model("mixtral-8x7b"), get_gpu("H100-SXM"), get_quant("fp8"), 2, 2)
    base = perf_point(dep, 1024, 128, 16, Efficiency(mfu, mbu))
    better = perf_point(dep, 1024, 128, 16, Efficiency(min(1.0, mfu + bump), min(1.0, mbu + bump)))
    assert better.ttft_s <= base.ttft_s
    assert better.itl_s <= base.itl_s


def test_slo_solver(llama8b_h100: Deployment) -> None:
    res = solve_slo(llama8b_h100, 1024, 256, SloTarget(500, 30))
    assert res.limited_by == "itl"
    assert res.point is not None
    assert res.point.itl_s * 1e3 <= 30
    beyond = perf_point(llama8b_h100, 1024, 256, res.max_concurrency + 1)
    assert beyond.itl_s * 1e3 > 30
    assert res.replicas_for(1000) == math.ceil(1000 / res.max_concurrency)
    assert res.cost_per_million_output(2.0) > 0


def test_slo_limited_by_ttft_memory_and_fit() -> None:
    dep = Deployment(load_model("llama-3.1-8b"), get_gpu("H100-SXM"), get_quant("bf16"), 2, 1)
    assert solve_slo(dep, 8000, 100, SloTarget(10, 1000)).limited_by == "ttft"
    assert solve_slo(dep, 1024, 256, SloTarget(10_000, 10_000)).limited_by == "max_num_seqs"
    tight = Deployment(load_model("llama-3.1-8b"), get_gpu("L4"), get_quant("bf16"), 2, 1)
    assert solve_slo(tight, 16_000, 1000, SloTarget(1e6, 1e6)).limited_by == "kv_memory"
    big = Deployment(load_model("llama-3.3-70b"), get_gpu("L4"), get_quant("bf16"), 2, 1)
    res = solve_slo(big, 1024, 256, SloTarget(500, 50))
    assert (res.max_concurrency, res.limited_by, res.point) == (0, "fit", None)
    assert math.isinf(res.cost_per_million_output(1.0))
    with pytest.raises(PlannerError):
        res.replicas_for(10)
    with pytest.raises(PlannerError):
        SloTarget(0, 10)

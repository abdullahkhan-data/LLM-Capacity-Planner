from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from capacity_planner import (
    BUNDLED_MODELS,
    GPUS,
    PlannerError,
    VllmAssumptions,
    get_gpu,
    get_quant,
    kv_bytes_per_sequence,
    kv_bytes_per_token,
    kv_dtype_bytes,
    load_model,
    plan_memory,
    weight_bytes,
)
from capacity_planner.memory import expert_fraction, kv_bytes_for_context, validate_tp
from capacity_planner.quant import QUANT_SCHEMES

models_st = st.sampled_from(sorted(BUNDLED_MODELS))


def _valid_tp(model: str, tp: int) -> int:
    try:
        validate_tp(load_model(model), tp)
    except PlannerError:
        return 1
    return tp


def test_quant_lookup_and_aliases() -> None:
    assert get_quant("INT4").name == "awq"
    assert get_quant("bfloat16").name == "bf16"
    assert kv_dtype_bytes("fp8_e4m3") == 1
    with pytest.raises(PlannerError):
        get_quant("int3")
    with pytest.raises(PlannerError):
        kv_dtype_bytes("int2")


def test_gpu_lookup() -> None:
    assert get_gpu("h100sxm").id == "H100-SXM"
    assert get_gpu("rtx 4090").id == "RTX-4090"
    assert get_gpu("h100").id == "H100-SXM"
    assert get_gpu(GPUS["L4"]) is GPUS["L4"]
    with pytest.raises(PlannerError):
        get_gpu("v100")


def test_catalog_dense_fp8_is_twice_bf16() -> None:
    # Sanity check against accidentally mixing sparse and dense datasheet figures.
    for gpu in GPUS.values():
        assert gpu.fp8_tflops is None or gpu.fp8_tflops == pytest.approx(2 * gpu.bf16_tflops, rel=0.02)


def test_tp_validation() -> None:
    spec = load_model("llama-3.1-8b")
    for bad in (0, 3, 5):
        with pytest.raises(PlannerError):
            validate_tp(spec, bad)
    with pytest.raises(PlannerError):
        validate_tp(load_model("qwen2.5-7b"), 8)  # 28 query heads


@pytest.mark.parametrize("kwargs", [{"gpu_memory_utilization": 0.0}, {"block_size": 0}, {"cuda_graph_gib": -1.0}])
def test_assumption_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(PlannerError):
        VllmAssumptions(**kwargs)  # type: ignore[arg-type]


def test_plan_does_not_fit_and_warnings() -> None:
    mem = plan_memory(load_model("llama-3.3-70b"), get_gpu("L4"), get_quant("bf16"), 2, 1, 8192)
    assert not mem.fits
    assert mem.kv_pool_bytes < 0
    assert mem.max_concurrent_seqs == 0
    assert any("exceed" in w for w in mem.warnings)
    assert mem.breakdown(1)["overcommit"] > 0

    small = load_model("llama-3.1-8b")
    long = plan_memory(small, get_gpu("L4"), get_quant("fp8"), 2, 1, 200_000)
    assert any("max_position_embeddings" in w for w in long.warnings)
    assert any("cannot hold" in w for w in long.warnings)
    t4 = plan_memory(small, get_gpu("T4"), get_quant("bf16"), 2, 1, 1024)
    assert any("BF16" in w for w in t4.warnings)
    a100 = plan_memory(small, get_gpu("A100-80GB"), get_quant("fp8"), 2, 1, 1024)
    assert any("W8A16" in w for w in a100.warnings)
    assert not any("pre-Ampere" in w for w in a100.warnings)
    with pytest.raises(PlannerError):
        plan_memory(small, get_gpu("L4"), get_quant("fp8"), 2, 1, 0)


@pytest.mark.parametrize("quant", ["fp8", "mxfp4"])
def test_pre_ampere_gpu_flags_unsupported_quant(quant: str) -> None:
    # vLLM's FP8 and MXFP4 methods require compute capability 8.0; a T4 (7.5) cannot load them,
    # so the planner must not claim a W8A16 fallback there.
    mem = plan_memory(load_model("gpt-oss-20b"), get_gpu("T4"), get_quant(quant), 2, 1, 1024)
    assert any("pre-Ampere" in w for w in mem.warnings)
    assert not any("W8A16" in w for w in mem.warnings)


def test_mxfp4_on_dense_model_warns_and_stays_16_bit() -> None:
    spec = load_model("llama-3.1-8b")
    mem = plan_memory(spec, get_gpu("L40S"), get_quant("mxfp4"), 2, 1, 1024)
    bf16 = plan_memory(spec, get_gpu("L40S"), get_quant("bf16"), 2, 1, 1024)
    assert mem.weights_bytes == bf16.weights_bytes
    assert any("dense" in w for w in mem.warnings)
    moe = plan_memory(load_model("gpt-oss-20b"), get_gpu("L40S"), get_quant("mxfp4"), 2, 1, 1024)
    assert not any("dense" in w for w in moe.warnings)


def test_breakdown_sums_to_gpu_memory() -> None:
    mem = plan_memory(load_model("llama-3.1-8b"), get_gpu("L40S"), get_quant("fp8"), 1, 1, 8192)
    assert sum(mem.breakdown(10).values()) == pytest.approx(mem.gpu_total_bytes, rel=1e-12)
    assert mem.kv_cache_tokens % 16 == 0


def test_expert_fraction_bounds() -> None:
    moe = load_model("mixtral-8x7b")
    assert expert_fraction(moe, 0) == 0.0
    assert expert_fraction(moe, 1) == pytest.approx(2 / 8)
    assert expert_fraction(moe, 1000) == pytest.approx(1.0)
    assert expert_fraction(load_model("llama-3.1-8b"), 5) == 1.0


@given(models_st, st.integers(1, 200_000), st.integers(1, 200_000), st.sampled_from([1, 2]))
@settings(max_examples=200, deadline=None)
def test_kv_per_sequence_monotonic_in_context(model: str, a: int, b: int, kvb: int) -> None:
    spec = load_model(model)
    lo, hi = sorted((a, b))
    assert kv_bytes_per_sequence(spec, lo, kvb, 1, 16) <= kv_bytes_per_sequence(spec, hi, kvb, 1, 16)
    assert kv_bytes_for_context(spec, lo, kvb) <= kv_bytes_for_context(spec, hi, kvb)
    # Paged allocation never holds less than the exact cache.
    assert kv_bytes_per_sequence(spec, hi, kvb, 1, 16) >= kv_bytes_for_context(spec, hi, kvb)


@given(models_st, st.integers(1, 64_000), st.integers(1, 64_000))
@settings(max_examples=100, deadline=None)
def test_max_concurrency_non_increasing_in_context(model: str, a: int, b: int) -> None:
    spec = load_model(model)
    lo, hi = sorted((a, b))
    tp = _valid_tp(model, 8)
    m_lo = plan_memory(spec, get_gpu("B200"), get_quant("fp8"), 1, tp, lo)
    m_hi = plan_memory(spec, get_gpu("B200"), get_quant("fp8"), 1, tp, hi)
    assert m_hi.max_concurrent_seqs <= m_lo.max_concurrent_seqs
    assert m_hi.kv_pool_bytes == m_lo.kv_pool_bytes  # the pool does not depend on ctx


@given(models_st, st.integers(1, 1000), st.integers(1, 1000))
@settings(max_examples=100, deadline=None)
def test_kv_used_monotonic_in_batch(model: str, a: int, b: int) -> None:
    mem = plan_memory(load_model(model), get_gpu("MI300X"), get_quant("fp8"), 1, _valid_tp(model, 8), 4096)
    lo, hi = sorted((a, b))
    assert mem.kv_used_bytes(lo) <= mem.kv_used_bytes(hi)


@given(models_st)
@settings(max_examples=30, deadline=None)
def test_weight_bytes_monotonic_in_bits(model: str) -> None:
    spec = load_model(model)
    sizes = [weight_bytes(spec, QUANT_SCHEMES[q]).total for q in ("awq", "fp8", "bf16")]
    assert sizes == sorted(sizes)
    # Expert-only MXFP4 still beats BF16 everywhere and only differs from it for MoE models.
    mx = weight_bytes(spec, QUANT_SCHEMES["mxfp4"]).total
    assert (mx < sizes[-1]) if spec.is_moe else (mx == sizes[-1])


@given(models_st, st.sampled_from([1, 2, 4, 8]))
@settings(max_examples=60, deadline=None)
def test_tp_sharding_conserves_kv(model: str, tp: int) -> None:
    """Sharded KV summed over ranks equals the unsharded cache (or a replicated multiple)."""
    spec = load_model(model)
    if _valid_tp(model, tp) != tp:
        return
    per_rank = kv_bytes_per_token(spec, 2, tp)
    full = kv_bytes_per_token(spec, 2, 1)
    if spec.attention == "mla":
        assert per_rank == full  # latent cache is replicated on every rank
    elif spec.num_kv_heads >= tp:
        assert per_rank * tp == full
    else:
        assert per_rank * spec.num_kv_heads == full  # one replicated head per rank


@given(models_st, st.sampled_from(["bf16", "fp8", "awq"]), st.sampled_from([1, 2, 4, 8]))
@settings(max_examples=60, deadline=None)
def test_weights_per_gpu_conserved(model: str, quant: str, tp: int) -> None:
    spec = load_model(model)
    tp = _valid_tp(model, tp)
    mem = plan_memory(spec, get_gpu("B200"), get_quant(quant), 2, tp, 1024)
    assert mem.weights_bytes * tp == pytest.approx(weight_bytes(spec, get_quant(quant)).total, rel=1e-12)


def test_unit_consistency() -> None:
    gpu = get_gpu("H100-SXM")
    assert gpu.memory_bytes == 80 * 1024**3
    assert gpu.bandwidth_bytes_per_s == 3.35e12
    assert gpu.peak_flops("fp8") == 1978.9e12
    assert get_gpu("A100-80GB").peak_flops("fp8") == 312e12  # no FP8: falls back to BF16


def test_mig_slice_scales_linearly() -> None:
    h100 = get_gpu("H100-SXM")
    profile = h100.mig_profiles[0]
    s = h100.mig_slice(profile)
    assert s.memory_gib == 10
    assert s.k8s_resource == "nvidia.com/mig-1g.10gb"
    assert s.bf16_tflops == pytest.approx(h100.bf16_tflops / 7)
    assert get_gpu("A100-80GB").mig_slice(profile).fp8_tflops is None

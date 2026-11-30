from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from capacity_planner import (
    Deployment,
    Efficiency,
    Measurement,
    PlannerError,
    fit_efficiency,
    get_gpu,
    get_quant,
    load_measurements,
    load_model,
    perf_point,
)
from capacity_planner.calibrate import read_aiperf_json, read_guidellm, read_perf_csv


@pytest.fixture
def t4() -> Deployment:
    return Deployment(load_model("qwen2.5-1.5b"), get_gpu("T4"), get_quant("fp16"), 2, 1)


def _synthetic(dep: Deployment, eff: Efficiency) -> list[Measurement]:
    out = []
    for c in (1, 4, 16, 32):
        pt = perf_point(dep, 512, 128, c, eff)
        out.append(Measurement(f"c={c}", c, 512, 128, pt.ttft_s * 1e3, pt.itl_s * 1e3))
    return out


@given(st.floats(0.1, 0.9), st.floats(0.2, 0.95))
@example(mfu=0.5, mbu=0.2)  # regression: compass search stalled on a roofline ridge
@settings(max_examples=60, deadline=None)
def test_fit_recovers_known_efficiency(mfu: float, mbu: float) -> None:
    dep = Deployment(load_model("qwen2.5-1.5b"), get_gpu("T4"), get_quant("fp16"), 2, 1)
    true = Efficiency(mfu, mbu)
    fit = fit_efficiency(dep, _synthetic(dep, true))
    assert fit.rmse_log < 0.01
    # A parameter is identifiable only if some measured phase is bound by it.
    if perf_point(dep, 512, 128, 1, true).prefill.bound == "compute":
        assert fit.efficiency.mfu == pytest.approx(mfu, rel=0.01)
    if perf_point(dep, 512, 128, 1, true).decode.bound == "memory":
        assert fit.efficiency.mbu == pytest.approx(mbu, rel=0.01)
    assert not fit.underdetermined


def test_example_files_parse_and_fit(root: Path, t4: Deployment) -> None:
    guidellm = load_measurements(root / "examples" / "guidellm_format_example.json")
    assert [m.concurrency for m in guidellm] == [1, 4, 8, 16, 32]
    fit = fit_efficiency(t4, guidellm)
    assert fit.efficiency.mfu == pytest.approx(0.42, abs=0.03)
    assert fit.efficiency.mbu == pytest.approx(0.63, abs=0.03)
    assert fit.mean_abs_pct_error < 5

    aiperf = load_measurements(root / "examples" / "aiperf_format_example.json")
    assert aiperf[0].concurrency == 16
    csv = load_measurements(root / "examples" / "genai_perf_format_example.csv", concurrency=16)
    assert csv[0].ttft_ms == pytest.approx(aiperf[0].ttft_ms)
    assert csv[0].output_tokens_per_s is not None
    assert fit_efficiency(t4, csv).underdetermined


def test_guidellm_median_and_percentiles(root: Path) -> None:
    data = json.loads((root / "examples" / "guidellm_format_example.json").read_text("utf-8"))
    mean = read_guidellm(data, "mean")
    p95 = read_guidellm(data, "p95")
    assert p95[2].ttft_ms is not None
    assert mean[2].ttft_ms is not None
    assert p95[2].ttft_ms == pytest.approx(mean[2].ttft_ms * 1.3)


def test_guidellm_legacy_args_and_fallbacks() -> None:
    metrics: dict[str, Any] = {
        "prompt_token_count": {"successful": {"mean": 100}},
        "output_token_count": {"successful": {"mean": 50}},
        "time_to_first_token_ms": {"successful": {"mean": 20}},
        "inter_token_latency_ms": {"successful": {"median": 5}},
        "request_concurrency": {"successful": {"mean": 3.7}},
    }
    data = {
        "benchmarks": [
            {"args": {"strategy": {"type_": "concurrent", "streams": 8}}, "metrics": metrics},
            {"metrics": metrics},
            {"metrics": "broken"},
            {"metrics": {"prompt_token_count": {"successful": {"mean": 1}}}},
        ]
    }
    out = read_guidellm(data)
    assert [m.concurrency for m in out] == [8, 3.7]
    assert out[0].itl_ms is None  # mean missing
    with pytest.raises(PlannerError):
        read_guidellm({"benchmarks": []})
    with pytest.raises(PlannerError):
        read_guidellm({})


def test_aiperf_concurrency_sources() -> None:
    base = {
        "time_to_first_token": {"unit": "ms", "avg": 10},
        "inter_token_latency": {"unit": "ms", "avg": 2},
        "input_sequence_length": {"avg": 100},
        "output_sequence_length": {"avg": 20},
    }
    assert read_aiperf_json({**base, "input_config": {"phases": [{"concurrency": 12}]}})[0].concurrency == 12
    variation = {"run_info": {"variation_values": {"phases.profiling.concurrency": 40}}}
    assert read_aiperf_json({**base, **variation})[0].concurrency == 40
    assert read_aiperf_json(base, concurrency=3)[0].concurrency == 3
    with pytest.raises(PlannerError, match="concurrency"):
        read_aiperf_json(base)
    with pytest.raises(PlannerError, match="sequence_length"):
        read_aiperf_json({"time_to_first_token": {"avg": 1}}, concurrency=1)


def test_csv_errors() -> None:
    with pytest.raises(PlannerError):
        read_perf_csv("Metric,avg\nTime To First Token (ms),5\n", 1)
    text = "Metric,avg\nInput Sequence Length (tokens),10\nOutput Sequence Length,2\nInter Token Latency,n/a\n"
    out = read_perf_csv(text, 2)
    assert out[0].itl_ms is None
    assert read_perf_csv("Other,x\n1,2\n\n" + text, 2)[0].prompt_tokens == 10


def test_load_measurements_errors(tmp_path: Path) -> None:
    csv_path = tmp_path / "x.csv"
    csv_path.write_text("Metric,avg\n", encoding="utf-8")
    with pytest.raises(PlannerError, match="concurrency"):
        load_measurements(csv_path)
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(PlannerError):
        load_measurements(bad)
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    with pytest.raises(PlannerError, match="JSON object"):
        load_measurements(arr)
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(PlannerError, match="unrecognised"):
        load_measurements(other)


def test_fit_errors(t4: Deployment) -> None:
    with pytest.raises(PlannerError):
        fit_efficiency(t4, [])
    with pytest.raises(PlannerError, match="no TTFT"):
        fit_efficiency(t4, [Measurement("x", 1, 10, 10, None, None)])

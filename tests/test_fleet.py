from __future__ import annotations

import math

import pytest

from capacity_planner import FleetCandidate, PlannerError, SloTarget, TrafficProfile, get_gpu, load_model, plan_fleet
from capacity_planner.fleet import evaluate_candidate


def test_parse_candidates() -> None:
    c = FleetCandidate.parse("2xL40S:fp8:fp8", {"L40S": 1.5})
    assert (c.gpu.id, c.tp, c.quant, c.kv_dtype, c.usd_per_gpu_hour) == ("L40S", 2, "fp8", "fp8", 1.5)
    assert c.label == "2x L40S fp8, kv fp8"
    d = FleetCandidate.parse("rtx-4090")
    assert (d.gpu.id, d.tp, d.quant, d.usd_per_gpu_hour) == ("RTX-4090", 1, "bf16", None)
    assert FleetCandidate.parse("H100-SXM:awq").label == "1x H100-SXM awq"
    with pytest.raises(PlannerError):
        FleetCandidate.parse("2xL40S:int3")


def test_traffic_validation_and_defaults() -> None:
    t = TrafficProfile(2.0, 1000, 200, peak_factor=3)
    assert t.peak_requests_per_s == 6.0
    assert t.max_model_len == 2400
    assert TrafficProfile(1, 1000, 200, 3000, 500).max_model_len == 3500
    for bad in ((0, 1, 1), (1, 0, 1)):
        with pytest.raises(PlannerError):
            TrafficProfile(*bad)
    with pytest.raises(PlannerError):
        TrafficProfile(1, 1, 1, peak_factor=0.5)


def test_replicas_follow_littles_law() -> None:
    spec = load_model("llama-3.1-8b")
    traffic = TrafficProfile(5.0, 1000, 200, peak_factor=2)
    opt = evaluate_candidate(spec, FleetCandidate(get_gpu("L40S"), 1, "fp8", "auto", 1.0), traffic, SloTarget(800, 40))
    assert opt.feasible
    assert opt.slo is not None
    assert opt.slo.point is not None
    rps = opt.slo.max_concurrency / opt.slo.point.round_s  # Little's law: L = lambda * W
    assert opt.requests_per_s_per_replica == pytest.approx(rps)
    assert opt.replicas == math.ceil(10.0 / rps)
    assert opt.peak_utilization <= 1.0
    assert opt.usd_per_hour == opt.gpus * 1.0
    assert opt.usd_per_month == pytest.approx(opt.gpus * 730)
    # Cost per token at average load: $/hour / (5 req/s x 200 tokens x 3600 s) x 1e6.
    assert opt.usd_per_million_output == pytest.approx(opt.gpus / (5 * 200 * 3600) * 1e6)


def test_ranking_and_recommendation() -> None:
    spec = load_model("llama-3.3-70b")
    traffic = TrafficProfile(4.0, 1500, 300, peak_factor=2)
    target = SloTarget(1500, 60)
    priced = [
        FleetCandidate(get_gpu("H100-SXM"), 2, "fp8", "auto", 3.0),
        FleetCandidate(get_gpu("L40S"), 4, "fp8", "fp8", 0.5),
        FleetCandidate(get_gpu("T4"), 1, "bf16", "auto", 0.35),
        FleetCandidate(get_gpu("L4"), 3, "awq", "auto", 0.5),
    ]
    result = plan_fleet(spec, priced, traffic, target)
    feasible = [o for o in result.options if o.feasible]
    costs = [o.usd_per_hour for o in feasible]
    assert costs == sorted(costs)  # type: ignore[type-var]
    assert not result.options[-1].feasible
    assert "Recommended" in result.recommendation
    assert "cheaper than" in result.recommendation
    infeasible_reasons = {o.candidate.gpu.id: o.reason for o in result.options if not o.feasible}
    assert "does not fit" in infeasible_reasons["T4"]
    assert "divisible" in infeasible_reasons["L4"]

    unpriced = plan_fleet(spec, [FleetCandidate(c.gpu, c.tp, c.quant, c.kv_dtype) for c in priced[:2]], traffic, target)
    assert "fewest GPUs" in unpriced.recommendation
    assert "Runner-up" in unpriced.recommendation


def test_min_replicas_floor() -> None:
    spec = load_model("llama-3.1-8b")
    cand = [FleetCandidate(get_gpu("H100-SXM"), 1, "fp8", "auto", 2.0)]
    one = plan_fleet(spec, cand, TrafficProfile(0.1, 500, 100), SloTarget(1000, 50))
    two = plan_fleet(spec, cand, TrafficProfile(0.1, 500, 100), SloTarget(1000, 50), min_replicas=2)
    assert (one.options[0].replicas, two.options[0].replicas) == (1, 2)
    assert two.options[0].peak_utilization == pytest.approx(one.options[0].peak_utilization / 2)
    with pytest.raises(PlannerError):
        plan_fleet(spec, cand, TrafficProfile(0.1, 500, 100), SloTarget(1000, 50), min_replicas=0)


def test_no_feasible_and_slo_miss() -> None:
    spec = load_model("llama-3.3-70b")
    traffic = TrafficProfile(1.0, 1000, 100)
    miss = evaluate_candidate(spec, FleetCandidate(get_gpu("L40S"), 2, "fp8"), traffic, SloTarget(10_000, 5))
    assert not miss.feasible
    assert "misses the SLO" in miss.reason
    result = plan_fleet(spec, [FleetCandidate(get_gpu("T4"))], traffic, SloTarget(100, 10))
    assert result.recommendation.startswith("No candidate")
    with pytest.raises(PlannerError):
        plan_fleet(spec, [], traffic, SloTarget(1, 1))

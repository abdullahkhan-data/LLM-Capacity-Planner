"""Fleet planning: GPUs, replicas and cost to serve a traffic profile within SLOs.

For each candidate configuration we find the largest per-replica concurrency
that meets the SLO (:func:`capacity_planner.slo.solve_slo`). At that operating
point a replica completes ``c / T`` requests per second (Little's law: ``c``
requests in flight, each taking one round ``T``). Replicas are provisioned for
peak traffic; cost per token is reported at average traffic, because that is
what the fleet actually serves over a month.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from capacity_planner.errors import PlannerError
from capacity_planner.gpus import GPU, get_gpu
from capacity_planner.memory import VllmAssumptions
from capacity_planner.models import ModelSpec
from capacity_planner.perf import Deployment, Efficiency
from capacity_planner.quant import get_quant, kv_dtype_bytes
from capacity_planner.slo import SloResult, SloTarget, solve_slo

HOURS_PER_MONTH = 730


@dataclass(frozen=True, slots=True)
class TrafficProfile:
    """Average request rate plus token-length statistics."""

    requests_per_s: float
    prompt_tokens_mean: int
    output_tokens_mean: int
    prompt_tokens_max: int | None = None  # sizes --max-model-len; defaults to 2x the mean
    output_tokens_max: int | None = None
    peak_factor: float = 1.0  # peak / average request rate

    def __post_init__(self) -> None:
        if self.requests_per_s <= 0:
            raise PlannerError("requests_per_s must be > 0")
        if self.prompt_tokens_mean < 1 or self.output_tokens_mean < 1:
            raise PlannerError("token means must be >= 1")
        if self.peak_factor < 1:
            raise PlannerError("peak_factor must be >= 1")

    @property
    def peak_requests_per_s(self) -> float:
        return self.requests_per_s * self.peak_factor

    @property
    def max_model_len(self) -> int:
        prompt = self.prompt_tokens_max or 2 * self.prompt_tokens_mean
        output = self.output_tokens_max or 2 * self.output_tokens_mean
        return max(prompt + output, self.prompt_tokens_mean + self.output_tokens_mean)


@dataclass(frozen=True, slots=True)
class FleetCandidate:
    """One configuration to evaluate (``usd_per_gpu_hour`` is user-supplied)."""

    gpu: GPU
    tp: int = 1
    quant: str = "bf16"
    kv_dtype: str = "auto"
    usd_per_gpu_hour: float | None = None

    @property
    def label(self) -> str:
        kv = "" if self.kv_dtype in ("auto", "bf16", "fp16") else f", kv {self.kv_dtype}"
        return f"{self.tp}x {self.gpu.id} {self.quant}{kv}"

    @classmethod
    def parse(cls, text: str, prices: dict[str, float] | None = None) -> FleetCandidate:
        """Parse ``"2xL40S:fp8"`` / ``"H100-SXM:bf16:fp8"`` (count x GPU : quant [: kv dtype])."""
        parts = text.split(":")
        head = parts[0]
        count, sep, gpu_name = head.partition("x")
        if not sep or not count.strip().isdigit():
            count, gpu_name = "1", head
        gpu = get_gpu(gpu_name.strip())
        quant = parts[1] if len(parts) > 1 and parts[1] else "bf16"
        kv = parts[2] if len(parts) > 2 and parts[2] else "auto"
        get_quant(quant)
        kv_dtype_bytes(kv)
        price = (prices or {}).get(gpu.id)
        return cls(gpu, int(count), quant, kv, price)


@dataclass(frozen=True, slots=True)
class FleetOption:
    candidate: FleetCandidate
    feasible: bool
    slo: SloResult | None
    replicas: int
    gpus: int
    requests_per_s_per_replica: float
    usd_per_hour: float | None
    usd_per_million_output: float | None  # at average traffic
    peak_utilization: float  # peak load / fleet capacity
    reason: str

    @property
    def usd_per_month(self) -> float | None:
        return None if self.usd_per_hour is None else self.usd_per_hour * HOURS_PER_MONTH


@dataclass(frozen=True, slots=True)
class FleetPlan:
    traffic: TrafficProfile
    target: SloTarget
    options: tuple[FleetOption, ...]  # ranked, best first
    recommendation: str


def evaluate_candidate(
    spec: ModelSpec,
    cand: FleetCandidate,
    traffic: TrafficProfile,
    target: SloTarget,
    eff: Efficiency | None = None,
    vllm: VllmAssumptions | None = None,
    min_replicas: int = 1,
) -> FleetOption:
    def infeasible(reason: str, slo: SloResult | None = None) -> FleetOption:
        return FleetOption(cand, False, slo, 0, 0, 0.0, None, None, 0.0, reason)

    try:
        dep = Deployment(
            spec, cand.gpu, get_quant(cand.quant), kv_dtype_bytes(cand.kv_dtype), cand.tp, vllm or VllmAssumptions()
        )
    except PlannerError as exc:
        return infeasible(str(exc))
    ctx = traffic.max_model_len
    mem = dep.memory(ctx)
    if not mem.fits:
        return infeasible(f"does not fit: KV pool cannot hold one {ctx}-token sequence next to the weights")
    slo = solve_slo(dep, traffic.prompt_tokens_mean, traffic.output_tokens_mean, target, eff)
    if slo.point is None:
        return infeasible(f"misses the SLO even with one user ({slo.limited_by} too high)", slo)
    rps = slo.point.requests_per_s
    replicas = max(math.ceil(traffic.peak_requests_per_s / rps), min_replicas)
    gpus = replicas * cand.tp
    utilization = traffic.peak_requests_per_s / (replicas * rps)
    usd_hr = None if cand.usd_per_gpu_hour is None else cand.usd_per_gpu_hour * gpus
    usd_m = None
    if usd_hr is not None:
        tokens_per_hour = traffic.requests_per_s * traffic.output_tokens_mean * 3600
        usd_m = usd_hr / tokens_per_hour * 1e6
    reason = (
        f"{slo.max_concurrency} users/replica (limited by {slo.limited_by}) -> {rps:.2f} req/s per replica; "
        f"{replicas} replica(s) for {traffic.peak_requests_per_s:.2f} req/s peak = {gpus} GPU(s), "
        f"{utilization:.0%} busy at peak"
    )
    return FleetOption(cand, True, slo, replicas, gpus, rps, usd_hr, usd_m, utilization, reason)


def _rank_key(opt: FleetOption, all_priced: bool) -> tuple[int, float, int]:
    if not opt.feasible:
        return (1, 0.0, 0)
    cost = opt.usd_per_hour if (all_priced and opt.usd_per_hour is not None) else float(opt.gpus)
    return (0, cost, opt.gpus)


def plan_fleet(
    spec: ModelSpec,
    candidates: Sequence[FleetCandidate],
    traffic: TrafficProfile,
    target: SloTarget,
    eff: Efficiency | None = None,
    vllm: VllmAssumptions | None = None,
    min_replicas: int = 1,
) -> FleetPlan:
    """Evaluate and rank candidates. With prices for every feasible option, rank by $/hour; else by GPU count.

    ``min_replicas`` sets a floor for availability (e.g. 2 for N+1 redundancy).
    """
    if not candidates:
        raise PlannerError("no candidate configurations given")
    if min_replicas < 1:
        raise PlannerError("min_replicas must be >= 1")
    options = [evaluate_candidate(spec, c, traffic, target, eff, vllm, min_replicas) for c in candidates]
    feasible = [o for o in options if o.feasible]
    all_priced = bool(feasible) and all(o.usd_per_hour is not None for o in feasible)
    options.sort(key=lambda o: _rank_key(o, all_priced))
    if not feasible:
        recommendation = "No candidate meets the SLO. Relax the targets, quantize, or add larger GPUs."
    else:
        best = options[0]
        basis = "lowest $/hour" if all_priced else "fewest GPUs (add prices to rank by cost)"
        recommendation = f"Recommended: {best.candidate.label} x {best.replicas} replica(s) - {basis}. {best.reason}."
        if len(feasible) > 1:
            runner = options[1]
            if all_priced and best.usd_per_hour is not None and runner.usd_per_hour:
                saving = 1 - best.usd_per_hour / runner.usd_per_hour
                if saving < 0.005:
                    recommendation += (
                        f" Same $/hour as {runner.candidate.label}; preferred for needing fewer GPUs "
                        f"({best.gpus} vs {runner.gpus})."
                    )
                else:
                    recommendation += f" {saving:.0%} cheaper than {runner.candidate.label} ({runner.gpus} GPUs)."
            else:
                recommendation += f" Runner-up: {runner.candidate.label} with {runner.gpus} GPU(s)."
    return FleetPlan(traffic, target, tuple(options), recommendation)

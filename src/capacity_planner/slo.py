"""SLO solver: the largest concurrency that meets TTFT/ITL targets, and what it costs."""

from __future__ import annotations

import math
from dataclasses import dataclass

from capacity_planner.errors import PlannerError
from capacity_planner.perf import Deployment, Efficiency, PerfPoint, cost_per_million, perf_point


@dataclass(frozen=True, slots=True)
class SloTarget:
    """Latency targets in milliseconds, compared against the model's mean predictions."""

    ttft_ms: float
    itl_ms: float

    def __post_init__(self) -> None:
        if self.ttft_ms <= 0 or self.itl_ms <= 0:
            raise PlannerError("SLO targets must be > 0 ms")


@dataclass(frozen=True, slots=True)
class SloResult:
    max_concurrency: int  # per replica; 0 means the SLO is unreachable
    limited_by: str  # "ttft", "itl", "kv_memory", "max_num_seqs" or "fit"
    point: PerfPoint | None  # metrics at max_concurrency
    memory_cap: int  # concurrency limit from KV memory and max_num_seqs
    gpus_per_replica: int

    def replicas_for(self, users: int) -> int:
        if self.max_concurrency == 0:
            raise PlannerError("SLO is unreachable for this deployment")
        return math.ceil(users / self.max_concurrency)

    def cost_per_million_output(self, usd_per_gpu_hour: float) -> float:
        if self.point is None:
            return float("inf")
        return cost_per_million(usd_per_gpu_hour, self.gpus_per_replica, self.point.output_tokens_per_s)


def solve_slo(
    dep: Deployment,
    prompt: int,
    output: int,
    target: SloTarget,
    eff: Efficiency | None = None,
) -> SloResult:
    """Scan concurrency upward until a target or a memory limit is violated.

    The KV pool is sized for sequences of ``prompt + output`` tokens.
    """
    mem = dep.memory(prompt + output)
    kv_cap = max(mem.max_concurrent_seqs, 0)
    cap = min(kv_cap, dep.vllm.max_num_seqs)
    if cap < 1:
        return SloResult(0, "fit", None, cap, dep.tp)
    best: PerfPoint | None = None
    limited_by = "kv_memory" if kv_cap <= dep.vllm.max_num_seqs else "max_num_seqs"
    for c in range(1, cap + 1):
        point = perf_point(dep, prompt, output, c, eff)
        if point.ttft_s * 1e3 > target.ttft_ms:
            limited_by = "ttft"
            break
        if point.itl_s * 1e3 > target.itl_ms:
            limited_by = "itl"
            break
        best = point
    return SloResult(best.concurrency if best else 0, limited_by, best, cap, dep.tp)

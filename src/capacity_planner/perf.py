"""Roofline latency/throughput model for one tensor-parallel replica.

* **Prefill** is compute-bound: ``FLOPs = 2 * N * P + attention`` divided by
  ``peak FLOP/s * MFU``.
* **Decode** is memory-bound at small batch: each step streams the weights
  plus every active sequence's KV cache from HBM, divided by
  ``bandwidth * MBU``. Each phase takes the max of its compute and memory
  times, so large batches turn compute-bound on their own.
* **Concurrency**: a closed loop of ``c`` users, each sending a ``P``-token
  prompt and receiving ``O`` tokens, under continuous batching. One "round"
  in which every user completes one request takes ``c * t_prefill + O *
  t_decode(c)``. Other users' prefills stall the shared decode batch, which
  is what inflates ITL under load.

MFU/MBU defaults are generic planning assumptions, not measurements. Use
``capplan calibrate`` to fit them to your own benchmark results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from capacity_planner.errors import PlannerError
from capacity_planner.gpus import GPU
from capacity_planner.memory import (
    MemoryPlan,
    VllmAssumptions,
    WeightBytes,
    kv_bytes_for_context,
    plan_memory,
    validate_tp,
    weight_bytes,
)
from capacity_planner.models import ModelSpec, param_breakdown
from capacity_planner.quant import QuantScheme

DEFAULT_MFU = 0.5
DEFAULT_MBU = 0.7


@dataclass(frozen=True, slots=True)
class Efficiency:
    """Fraction of datasheet peak achieved: MFU for prefill FLOPs, MBU for decode bytes."""

    mfu: float = DEFAULT_MFU
    mbu: float = DEFAULT_MBU

    def __post_init__(self) -> None:
        if not (0.0 < self.mfu <= 1.0 and 0.0 < self.mbu <= 1.0):
            raise PlannerError("MFU and MBU must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class Deployment:
    """A model served on ``tp`` GPUs of one type (one replica)."""

    spec: ModelSpec
    gpu: GPU
    quant: QuantScheme
    kv_bytes: int  # bytes per KV element (2 for bf16/fp16, 1 for fp8)
    tp: int = 1
    vllm: VllmAssumptions = field(default_factory=VllmAssumptions)

    def __post_init__(self) -> None:
        validate_tp(self.spec, self.tp)

    @property
    def weights(self) -> WeightBytes:
        return weight_bytes(self.spec, self.quant)

    @property
    def peak_flops_per_gpu(self) -> float:
        return self.gpu.peak_flops(self.quant.compute)

    def memory(self, ctx: int) -> MemoryPlan:
        return plan_memory(self.spec, self.gpu, self.quant, self.kv_bytes, self.tp, ctx, self.vllm)


# ----------------------------------------------------------------------------- FLOPs


def _attn_flops_per_score(spec: ModelSpec) -> int:
    """FLOPs per (query, key) pair summed over heads: QK^T plus attention x V."""
    return 2 * spec.num_heads * (spec.qk_head_dim + spec.value_head_dim)


def _causal_pairs(tokens: int, window: int) -> float:
    """Number of (query, key) pairs in causal attention over ``tokens`` tokens.

    With a sliding window each query attends to at most ``window`` keys.
    """
    if window <= 0 or tokens <= window:
        return tokens * (tokens + 1) / 2
    return window * (window + 1) / 2 + (tokens - window) * window


def prefill_flops(spec: ModelSpec, prompt: int) -> float:
    """Total FLOPs to prefill one prompt of ``prompt`` tokens (all TP ranks)."""
    n_sliding = spec.num_sliding_layers
    n_full = spec.num_layers - n_sliding
    pairs = n_full * _causal_pairs(prompt, 0) + n_sliding * _causal_pairs(prompt, spec.sliding_window)
    return 2.0 * param_breakdown(spec).compute_params * prompt + _attn_flops_per_score(spec) * pairs


def decode_flops_per_token(spec: ModelSpec, context: float) -> float:
    """FLOPs to generate one token for a sequence currently holding ``context`` tokens."""
    n_sliding = spec.num_sliding_layers
    n_full = spec.num_layers - n_sliding
    kept = min(context, spec.sliding_window) if n_sliding else 0.0
    pairs = n_full * context + n_sliding * kept
    return 2.0 * param_breakdown(spec).compute_params + _attn_flops_per_score(spec) * pairs


# ------------------------------------------------------------------------ step times


@dataclass(frozen=True, slots=True)
class StepTime:
    seconds: float
    compute_s: float
    memory_s: float

    @property
    def bound(self) -> str:
        return "compute" if self.compute_s >= self.memory_s else "memory"


def prefill_time(dep: Deployment, prompt: int, eff: Efficiency) -> StepTime:
    """Time to prefill one prompt on the replica."""
    flops = prefill_flops(dep.spec, prompt) / dep.tp
    weights_read = dep.weights.decode_read(dep.spec, prompt) / dep.tp
    kv_write = kv_bytes_for_context(dep.spec, prompt, dep.kv_bytes, dep.tp)
    compute = flops / (dep.peak_flops_per_gpu * eff.mfu)
    memory = (weights_read + kv_write) / (dep.gpu.bandwidth_bytes_per_s * eff.mbu)
    return StepTime(max(compute, memory), compute, memory)


def decode_step_time(dep: Deployment, batch: int, context: float, eff: Efficiency) -> StepTime:
    """Time of one decode step for ``batch`` sequences of average length ``context``."""
    flops = batch * decode_flops_per_token(dep.spec, context) / dep.tp
    weights_read = dep.weights.decode_read(dep.spec, batch) / dep.tp
    kv_read = batch * kv_bytes_for_context(dep.spec, context, dep.kv_bytes, dep.tp)
    compute = flops / (dep.peak_flops_per_gpu * eff.mfu)
    memory = (weights_read + kv_read) / (dep.gpu.bandwidth_bytes_per_s * eff.mbu)
    return StepTime(max(compute, memory), compute, memory)


# ----------------------------------------------------------------------- load points


@dataclass(frozen=True, slots=True)
class PerfPoint:
    """Predicted steady-state metrics for ``concurrency`` closed-loop users on one replica."""

    concurrency: int
    prompt_tokens: int
    output_tokens: int
    prefill: StepTime
    decode: StepTime
    ttft_s: float
    itl_s: float
    round_s: float

    @property
    def per_user_tokens_per_s(self) -> float:
        return 1.0 / self.itl_s

    @property
    def output_tokens_per_s(self) -> float:
        """Aggregate generated tokens per second on the replica."""
        return self.concurrency * self.output_tokens / self.round_s

    @property
    def total_tokens_per_s(self) -> float:
        return self.concurrency * (self.prompt_tokens + self.output_tokens) / self.round_s

    @property
    def requests_per_s(self) -> float:
        return self.concurrency / self.round_s

    @property
    def e2e_latency_s(self) -> float:
        return self.ttft_s + (self.output_tokens - 1) * self.itl_s


def perf_point(
    dep: Deployment,
    prompt: int,
    output: int,
    concurrency: int,
    eff: Efficiency | None = None,
) -> PerfPoint:
    """Predict TTFT, ITL and throughput at a given concurrency.

    ``TTFT = t_prefill + W`` where ``W`` is an M/D/1-style wait behind the
    other ``c - 1`` users' prefills (utilisation ``rho = (c - 1) t_prefill /
    T``), and ``ITL = t_decode(c) + (c - 1) t_prefill / O``.
    """
    e = eff or Efficiency()
    if prompt < 1 or output < 1 or concurrency < 1:
        raise PlannerError("prompt, output and concurrency must all be >= 1")
    pre = prefill_time(dep, prompt, e)
    avg_context = prompt + output / 2
    dec = decode_step_time(dep, concurrency, avg_context, e)
    round_s = concurrency * pre.seconds + output * dec.seconds
    rho = (concurrency - 1) * pre.seconds / round_s
    wait = rho * pre.seconds / (2 * (1 - rho))
    return PerfPoint(
        concurrency=concurrency,
        prompt_tokens=prompt,
        output_tokens=output,
        prefill=pre,
        decode=dec,
        ttft_s=pre.seconds + wait,
        itl_s=dec.seconds + (concurrency - 1) * pre.seconds / output,
        round_s=round_s,
    )


def cost_per_million(usd_per_gpu_hour: float, gpus: int, tokens_per_s: float) -> float:
    """USD per one million tokens at a sustained ``tokens_per_s``."""
    if usd_per_gpu_hour < 0:
        raise PlannerError("price must be >= 0")
    if tokens_per_s <= 0:
        return float("inf")
    return usd_per_gpu_hour * gpus / (tokens_per_s * 3600.0) * 1e6

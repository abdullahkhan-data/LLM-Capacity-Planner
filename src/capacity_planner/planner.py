"""High-level API: one call from (model, GPU, settings) to a full capacity plan.

>>> from capacity_planner import plan
>>> p = plan("llama-3.1-8b", "L40S", tp=1, quant="fp8", ctx=8192)
>>> p.memory.fits
True
"""

from __future__ import annotations

from dataclasses import dataclass

from capacity_planner.deploy import (
    DeployOptions,
    SharingOption,
    deployment_notes,
    k8s_yaml,
    sharing_options,
    vllm_args,
    vllm_command,
)
from capacity_planner.errors import PlannerError
from capacity_planner.gpus import GPU, get_gpu
from capacity_planner.memory import MemoryPlan, VllmAssumptions
from capacity_planner.models import BUNDLED_MODELS, ModelSpec, load_model
from capacity_planner.perf import Deployment, Efficiency, PerfPoint, perf_point
from capacity_planner.quant import get_quant, kv_dtype_bytes
from capacity_planner.slo import SloResult, SloTarget, solve_slo


@dataclass(frozen=True, slots=True)
class CapacityPlan:
    """Everything known about one deployment: memory, performance, SLO headroom, artifacts."""

    deployment: Deployment
    model_ref: str  # what to pass to `vllm serve`
    ctx: int
    prompt_tokens: int
    output_tokens: int
    efficiency: Efficiency
    memory: MemoryPlan
    target: SloTarget | None
    slo: SloResult | None
    concurrency: int
    perf: PerfPoint | None

    @property
    def workload_concurrency_cap(self) -> int:
        """Sequences of the *planned workload* (prompt + output tokens) that fit in the KV pool.

        vLLM allocates KV blocks on demand, so this (not the ``ctx``-length
        figure) bounds the running batch for the planned traffic.
        """
        mem = self.deployment.memory(self.prompt_tokens + self.output_tokens)
        return min(max(mem.max_concurrent_seqs, 1), self.deployment.vllm.max_num_seqs)

    @property
    def max_num_seqs(self) -> int:
        """Value for vLLM ``--max-num-seqs``: the SLO-safe concurrency when targets are given."""
        cap = self.workload_concurrency_cap
        if self.slo is not None and self.slo.max_concurrency > 0:
            return min(cap, self.slo.max_concurrency)
        return cap

    @property
    def served_name(self) -> str:
        return self.deployment.spec.name

    def vllm_args(self, port: int = 8000) -> list[str]:
        return vllm_args(self.deployment, self.model_ref, self.served_name, self.ctx, self.max_num_seqs, port)

    def vllm_command(self, port: int = 8000) -> str:
        return vllm_command(self.vllm_args(port))

    def k8s_yaml(self, opts: DeployOptions | None = None) -> str:
        return k8s_yaml(
            self.deployment, self.model_ref, self.served_name, self.ctx, self.max_num_seqs, opts or DeployOptions()
        )

    def notes(self) -> list[str]:
        return list(self.memory.warnings) + deployment_notes(self.deployment)

    def sharing(self) -> list[SharingOption]:
        return sharing_options(self.deployment, self.ctx)


def _resolve_model(model: str | ModelSpec) -> tuple[ModelSpec, str]:
    if isinstance(model, ModelSpec):
        bundled = BUNDLED_MODELS.get(model.name)
        return model, bundled.hf_repo if bundled else model.name
    spec = load_model(model)
    bundled = BUNDLED_MODELS.get(spec.name)
    if bundled:
        return spec, bundled.hf_repo
    return spec, model[3:] if model.startswith("hf:") else spec.name


def plan(
    model: str | ModelSpec,
    gpu: str | GPU = "H100-SXM",
    *,
    tp: int = 1,
    quant: str = "bf16",
    kv_dtype: str = "auto",
    ctx: int | None = None,
    prompt_tokens: int = 1024,
    output_tokens: int = 256,
    concurrency: int | None = None,
    ttft_ms: float | None = None,
    itl_ms: float | None = None,
    efficiency: Efficiency | None = None,
    vllm: VllmAssumptions | None = None,
) -> CapacityPlan:
    """Size a deployment.

    ``ctx`` (vLLM ``--max-model-len``) defaults to ``prompt + output``. With
    ``ttft_ms``/``itl_ms`` the SLO solver picks the concurrency; otherwise
    ``concurrency`` (default 1) is evaluated as given.
    """
    spec, model_ref = _resolve_model(model)
    dep = Deployment(spec, get_gpu(gpu), get_quant(quant), kv_dtype_bytes(kv_dtype), tp, vllm or VllmAssumptions())
    eff = efficiency or Efficiency()
    max_len = ctx if ctx is not None else prompt_tokens + output_tokens
    if prompt_tokens + output_tokens > max_len:
        raise PlannerError("prompt_tokens + output_tokens exceeds ctx (max-model-len)")
    memory = dep.memory(max_len)
    target = None
    slo = None
    if ttft_ms is not None or itl_ms is not None:
        target = SloTarget(ttft_ms or float("inf"), itl_ms or float("inf"))
        slo = solve_slo(dep, prompt_tokens, output_tokens, target, eff)
    if concurrency is None:
        concurrency = slo.max_concurrency if slo is not None and slo.max_concurrency > 0 else 1
    point = perf_point(dep, prompt_tokens, output_tokens, concurrency, eff) if memory.fits else None
    return CapacityPlan(
        deployment=dep,
        model_ref=model_ref,
        ctx=max_len,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        efficiency=eff,
        memory=memory,
        target=target,
        slo=slo,
        concurrency=concurrency,
        perf=point,
    )

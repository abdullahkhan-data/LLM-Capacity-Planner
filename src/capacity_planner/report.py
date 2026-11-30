"""JSON-ready dictionaries for every result type (CLI ``--json`` and the HTTP API)."""

from __future__ import annotations

import math
from typing import Any

from capacity_planner.calibrate import FitResult
from capacity_planner.fleet import FleetOption, FleetPlan
from capacity_planner.gpus import GPU
from capacity_planner.memory import MemoryPlan, weight_bytes
from capacity_planner.models import ModelSpec, param_breakdown
from capacity_planner.perf import Deployment, PerfPoint
from capacity_planner.planner import CapacityPlan
from capacity_planner.slo import SloResult

SCHEMA_VERSION = "1"


def _finite(value: float | None) -> float | None:
    if value is None or math.isinf(value) or math.isnan(value):
        return None
    return value


def model_dict(spec: ModelSpec) -> dict[str, Any]:
    p = param_breakdown(spec)
    return {
        "name": spec.name,
        "model_type": spec.model_type,
        "attention": spec.attention_label,
        "layers": spec.num_layers,
        "hidden_size": spec.hidden_size,
        "num_heads": spec.num_heads,
        "num_kv_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "moe": {"experts": spec.num_experts, "active": spec.experts_per_token} if spec.is_moe else None,
        "sliding_window": spec.sliding_window or None,
        "sliding_layers": spec.num_sliding_layers,
        "params_total": p.total,
        "params_active": p.active,
        "max_position_embeddings": spec.max_position_embeddings,
    }


def gpu_dict(gpu: GPU) -> dict[str, Any]:
    return {
        "id": gpu.id,
        "name": gpu.name,
        "memory_gib": gpu.memory_gib,
        "bandwidth_gbps": gpu.bandwidth_gbps,
        "bf16_tflops": gpu.bf16_tflops,
        "fp8_tflops": gpu.fp8_tflops,
        "mig_profiles": [m.name for m in gpu.mig_profiles],
        "source_url": gpu.source_url,
    }


def deployment_dict(dep: Deployment) -> dict[str, Any]:
    return {
        "model": dep.spec.name,
        "gpu": dep.gpu.id,
        "tp": dep.tp,
        "quant": dep.quant.name,
        "kv_cache_bytes_per_element": dep.kv_bytes,
        "weights_bytes_total": weight_bytes(dep.spec, dep.quant).total,
        "vllm": {
            "gpu_memory_utilization": dep.vllm.gpu_memory_utilization,
            "block_size": dep.vllm.block_size,
            "max_num_seqs": dep.vllm.max_num_seqs,
            "max_num_batched_tokens": dep.vllm.max_num_batched_tokens,
            "cuda_graph_gib": dep.vllm.cuda_graph_gib,
            "non_torch_gib": dep.vllm.non_torch_gib,
        },
    }


def memory_dict(mem: MemoryPlan) -> dict[str, Any]:
    return {
        "ctx": mem.ctx,
        "fits": mem.fits,
        "per_gpu_bytes": {
            "total": mem.gpu_total_bytes,
            "reserved": mem.reserved_bytes,
            "weights": mem.weights_bytes,
            "activations": mem.activation_bytes,
            "cuda_graphs": mem.cuda_graph_bytes,
            "non_torch": mem.non_torch_bytes,
            "kv_pool": mem.kv_pool_bytes,
        },
        "kv_bytes_per_token": mem.kv_bytes_per_token,
        "kv_bytes_per_seq": mem.kv_bytes_per_seq,
        "kv_cache_tokens": mem.kv_cache_tokens,
        "max_concurrent_seqs": mem.max_concurrent_seqs,
        "warnings": list(mem.warnings),
    }


def perf_dict(pt: PerfPoint) -> dict[str, Any]:
    return {
        "concurrency": pt.concurrency,
        "prompt_tokens": pt.prompt_tokens,
        "output_tokens": pt.output_tokens,
        "ttft_ms": pt.ttft_s * 1e3,
        "itl_ms": pt.itl_s * 1e3,
        "e2e_latency_s": pt.e2e_latency_s,
        "per_user_tokens_per_s": pt.per_user_tokens_per_s,
        "output_tokens_per_s": pt.output_tokens_per_s,
        "total_tokens_per_s": pt.total_tokens_per_s,
        "requests_per_s": pt.requests_per_s,
        "prefill_bound": pt.prefill.bound,
        "decode_bound": pt.decode.bound,
    }


def slo_dict(res: SloResult) -> dict[str, Any]:
    return {
        "max_concurrency": res.max_concurrency,
        "limited_by": res.limited_by,
        "memory_cap": res.memory_cap,
        "gpus_per_replica": res.gpus_per_replica,
        "at_max": perf_dict(res.point) if res.point else None,
    }


def plan_dict(p: CapacityPlan) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "model": model_dict(p.deployment.spec),
        "deployment": deployment_dict(p.deployment),
        "efficiency": {"mfu": p.efficiency.mfu, "mbu": p.efficiency.mbu},
        "memory": memory_dict(p.memory),
        "slo_target": None
        if p.target is None
        else {"ttft_ms": _finite(p.target.ttft_ms), "itl_ms": _finite(p.target.itl_ms)},
        "slo": slo_dict(p.slo) if p.slo else None,
        "perf": perf_dict(p.perf) if p.perf else None,
        "vllm_args": p.vllm_args(),
        "notes": p.notes(),
        "sharing": [{"kind": s.kind, "profile": s.profile, "note": s.note} for s in p.sharing()],
    }


def fit_dict(fit: FitResult) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "mfu": fit.efficiency.mfu,
        "mbu": fit.efficiency.mbu,
        "rmse_log": fit.rmse_log,
        "mean_abs_pct_error": fit.mean_abs_pct_error,
        "underdetermined": fit.underdetermined,
        "residuals": [
            {
                "run": r.label,
                "metric": r.metric,
                "measured_ms": r.measured_ms,
                "predicted_ms": r.predicted_ms,
                "rel_error": r.rel_error,
            }
            for r in fit.residuals
        ],
    }


def fleet_option_dict(o: FleetOption) -> dict[str, Any]:
    return {
        "config": o.candidate.label,
        "gpu": o.candidate.gpu.id,
        "tp": o.candidate.tp,
        "quant": o.candidate.quant,
        "kv_dtype": o.candidate.kv_dtype,
        "feasible": o.feasible,
        "max_concurrency_per_replica": o.slo.max_concurrency if o.slo else 0,
        "limited_by": o.slo.limited_by if o.slo else None,
        "requests_per_s_per_replica": o.requests_per_s_per_replica,
        "replicas": o.replicas,
        "gpus": o.gpus,
        "peak_utilization": o.peak_utilization,
        "usd_per_hour": o.usd_per_hour,
        "usd_per_month": o.usd_per_month,
        "usd_per_million_output_tokens": o.usd_per_million_output,
        "reason": o.reason,
    }


def fleet_dict(f: FleetPlan) -> dict[str, Any]:
    t = f.traffic
    return {
        "schema_version": SCHEMA_VERSION,
        "traffic": {
            "requests_per_s": t.requests_per_s,
            "peak_factor": t.peak_factor,
            "peak_requests_per_s": t.peak_requests_per_s,
            "prompt_tokens_mean": t.prompt_tokens_mean,
            "output_tokens_mean": t.output_tokens_mean,
            "max_model_len": t.max_model_len,
        },
        "slo_target": {"ttft_ms": _finite(f.target.ttft_ms), "itl_ms": _finite(f.target.itl_ms)},
        "options": [fleet_option_dict(o) for o in f.options],
        "recommendation": f.recommendation,
    }

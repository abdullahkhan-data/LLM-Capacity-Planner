"""First-principles LLM serving capacity planner, calibratable with benchmark results.

Quick start::

    from capacity_planner import plan

    p = plan("llama-3.1-8b", "L40S", quant="fp8", kv_dtype="fp8", ctx=8192, ttft_ms=500, itl_ms=50)
    p.memory.max_concurrent_seqs, p.slo.max_concurrency
    print(p.vllm_command())
    print(p.k8s_yaml())
"""

from capacity_planner.calibrate import FitResult, Measurement, fit_efficiency, load_measurements
from capacity_planner.deploy import DeployOptions
from capacity_planner.errors import PlannerError
from capacity_planner.fleet import FleetCandidate, FleetPlan, TrafficProfile, plan_fleet
from capacity_planner.gpus import GPU, GPUS, get_gpu
from capacity_planner.memory import (
    MemoryPlan,
    VllmAssumptions,
    kv_bytes_per_sequence,
    kv_bytes_per_token,
    plan_memory,
    weight_bytes,
)
from capacity_planner.models import BUNDLED_MODELS, ModelSpec, load_model, param_breakdown, spec_from_hf_config
from capacity_planner.perf import Deployment, Efficiency, PerfPoint, cost_per_million, perf_point
from capacity_planner.planner import CapacityPlan, plan
from capacity_planner.quant import QUANT_SCHEMES, get_quant, kv_dtype_bytes
from capacity_planner.slo import SloResult, SloTarget, solve_slo

Model = ModelSpec
"""Alias: a model architecture spec (``Model`` reads better in user code)."""

__version__ = "0.1.0"

__all__ = [
    "BUNDLED_MODELS",
    "GPU",
    "GPUS",
    "QUANT_SCHEMES",
    "CapacityPlan",
    "DeployOptions",
    "Deployment",
    "Efficiency",
    "FitResult",
    "FleetCandidate",
    "FleetPlan",
    "Measurement",
    "MemoryPlan",
    "Model",
    "ModelSpec",
    "PerfPoint",
    "PlannerError",
    "SloResult",
    "SloTarget",
    "TrafficProfile",
    "VllmAssumptions",
    "__version__",
    "cost_per_million",
    "fit_efficiency",
    "get_gpu",
    "get_quant",
    "kv_bytes_per_sequence",
    "kv_bytes_per_token",
    "kv_dtype_bytes",
    "load_measurements",
    "load_model",
    "param_breakdown",
    "perf_point",
    "plan",
    "plan_fleet",
    "plan_memory",
    "solve_slo",
    "spec_from_hf_config",
    "weight_bytes",
]

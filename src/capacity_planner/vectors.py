"""Shared test vectors and site data for the JavaScript port.

``python -m capacity_planner.vectors`` regenerates:

* ``site/data/models.json`` and ``site/data/gpus.json`` (copies of the bundled data)
* ``site/vectors.json``: inputs and Python outputs that ``tests_js/parity.mjs``
  (Node, in CI) and ``tests_js/parity.html`` (any browser) recompute with
  ``site/planner.js`` and compare within a relative tolerance.

``tests/test_vectors.py`` fails when the checked-in files are stale.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from capacity_planner.deploy import DeployOptions
from capacity_planner.fleet import FleetCandidate, TrafficProfile, plan_fleet
from capacity_planner.gpus import get_gpu
from capacity_planner.memory import VllmAssumptions
from capacity_planner.models import BUNDLED_MODELS, param_breakdown, spec_from_hf_config
from capacity_planner.perf import Efficiency, prefill_flops
from capacity_planner.planner import plan
from capacity_planner.slo import SloTarget

PLAN_CASES: list[dict[str, Any]] = [
    {"model": "llama-3.1-8b", "gpu": "H100-SXM", "tp": 1, "quant": "bf16", "kv_dtype": "auto", "ctx": 8192},
    {"model": "llama-3.1-8b", "gpu": "L40S", "tp": 2, "quant": "fp8", "kv_dtype": "fp8", "ctx": 8192},
    {"model": "llama-3.1-8b", "gpu": "T4", "tp": 1, "quant": "awq", "kv_dtype": "auto", "ctx": 4096},
    {"model": "llama-3.2-3b", "gpu": "L4", "tp": 1, "quant": "bf16", "kv_dtype": "fp8", "ctx": 16384},
    {"model": "llama-3.3-70b", "gpu": "H100-SXM", "tp": 4, "quant": "bf16", "kv_dtype": "auto", "ctx": 32768},
    {"model": "llama-3.3-70b", "gpu": "A100-80GB", "tp": 2, "quant": "awq", "kv_dtype": "fp8", "ctx": 8192},
    {"model": "llama-3.3-70b", "gpu": "L40S", "tp": 4, "quant": "fp8", "kv_dtype": "fp8", "ctx": 8192},
    {"model": "qwen2.5-1.5b", "gpu": "T4", "tp": 1, "quant": "fp16", "kv_dtype": "auto", "ctx": 8192},
    {"model": "qwen2.5-7b", "gpu": "A10G", "tp": 1, "quant": "int8", "kv_dtype": "auto", "ctx": 8192},
    {"model": "qwen2.5-72b", "gpu": "H200", "tp": 2, "quant": "fp8", "kv_dtype": "auto", "ctx": 32768},
    {"model": "qwen3-8b", "gpu": "RTX-4090", "tp": 1, "quant": "awq", "kv_dtype": "fp8", "ctx": 16384},
    {"model": "qwen3-30b-a3b", "gpu": "H100-PCIe", "tp": 1, "quant": "fp8", "kv_dtype": "auto", "ctx": 16384},
    {"model": "mistral-small-24b", "gpu": "L40S", "tp": 1, "quant": "fp8", "kv_dtype": "fp8", "ctx": 16384},
    {"model": "mixtral-8x7b", "gpu": "A100-80GB", "tp": 2, "quant": "bf16", "kv_dtype": "auto", "ctx": 32768},
    {"model": "gemma-2-9b", "gpu": "L4", "tp": 1, "quant": "awq", "kv_dtype": "auto", "ctx": 8192},
    {"model": "gemma-3-12b", "gpu": "L40S", "tp": 1, "quant": "bf16", "kv_dtype": "auto", "ctx": 32768},
    {"model": "phi-4", "gpu": "A100-40GB", "tp": 1, "quant": "gptq", "kv_dtype": "auto", "ctx": 16384},
    {"model": "gpt-oss-20b", "gpu": "L4", "tp": 1, "quant": "mxfp4", "kv_dtype": "auto", "ctx": 32768},
    {"model": "deepseek-v3", "gpu": "H200", "tp": 8, "quant": "fp8", "kv_dtype": "auto", "ctx": 32768},
    {"model": "deepseek-v3", "gpu": "MI300X", "tp": 8, "quant": "fp8", "kv_dtype": "fp8", "ctx": 65536},
    {"model": "llama-3.1-8b", "gpu": "B200", "tp": 1, "quant": "fp8", "kv_dtype": "fp8", "ctx": 131072},
    {"model": "qwen2.5-1.5b", "gpu": "T4", "tp": 1, "quant": "fp8", "kv_dtype": "auto", "ctx": 4096},
    {"model": "llama-3.2-3b", "gpu": "L4", "tp": 1, "quant": "mxfp4", "kv_dtype": "auto", "ctx": 8192},
]
# Shared workload/SLO settings for every plan case (overridable per case).
WORKLOAD: dict[str, Any] = {
    "prompt": 1024,
    "output": 256,
    "mfu": 0.5,
    "mbu": 0.7,
    "ttft_ms": 1000.0,
    "itl_ms": 50.0,
    "gpu_memory_utilization": 0.9,
    "max_num_seqs": 256,
}
MANIFEST_CASES: list[dict[str, Any]] = [
    {"case": 1, "platform": "kubernetes", "namespace": None, "replicas": 2, "model_cache_pvc": None},
    {"case": 4, "platform": "openshift", "namespace": "llm-serving", "replicas": 1, "model_cache_pvc": "hf-cache"},
    {"case": 19, "platform": "kubernetes", "namespace": "inference", "replicas": 1, "model_cache_pvc": None},
]
PARSE_CASES: list[dict[str, Any]] = [
    {
        "name": "mistral-7b-v0.1-style",
        "config": {
            "model_type": "mistral",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32000,
            "max_position_embeddings": 32768,
            "sliding_window": 4096,
        },
    },
    {
        "name": "qwen2-swa-enabled",
        "config": {
            "model_type": "qwen2",
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "vocab_size": 1000,
            "sliding_window": 512,
            "use_sliding_window": True,
            "max_window_layers": 6,
            "tie_word_embeddings": True,
        },
    },
    {
        "name": "qwen2-moe-shared",
        "config": {
            "model_type": "qwen2_moe",
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "moe_intermediate_size": 1408,
            "shared_expert_intermediate_size": 5632,
            "num_experts": 60,
            "num_experts_per_tok": 4,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [0],
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "vocab_size": 151936,
        },
    },
]
FLEET_CASES: list[dict[str, Any]] = [
    {
        "model": "llama-3.3-70b",
        "candidates": [
            {"gpu": "H100-SXM", "tp": 2, "quant": "fp8", "kv_dtype": "auto", "usd": 3.0},
            {"gpu": "L40S", "tp": 4, "quant": "fp8", "kv_dtype": "fp8", "usd": 1.0},
            {"gpu": "L4", "tp": 8, "quant": "awq", "kv_dtype": "auto", "usd": 0.5},
            {"gpu": "T4", "tp": 1, "quant": "bf16", "kv_dtype": "auto", "usd": 0.35},
        ],
        "rps": 4.0,
        "peak_factor": 2.0,
        "prompt": 1500,
        "output": 300,
        "prompt_max": None,
        "output_max": None,
        "ttft_ms": 1500.0,
        "itl_ms": 60.0,
    },
    {
        "model": "qwen3-30b-a3b",
        "candidates": [
            {"gpu": "L40S", "tp": 1, "quant": "fp8", "kv_dtype": "auto", "usd": None},
            {"gpu": "A100-80GB", "tp": 1, "quant": "bf16", "kv_dtype": "auto", "usd": None},
        ],
        "rps": 10.0,
        "peak_factor": 1.5,
        "prompt": 800,
        "output": 400,
        "prompt_max": 6000,
        "output_max": 2000,
        "ttft_ms": 800.0,
        "itl_ms": 40.0,
        "min_replicas": 2,
    },
]


def _plan_case(case: dict[str, Any]) -> dict[str, Any]:
    w = {**WORKLOAD, **case}
    p = plan(
        w["model"],
        w["gpu"],
        tp=w["tp"],
        quant=w["quant"],
        kv_dtype=w["kv_dtype"],
        ctx=w["ctx"],
        prompt_tokens=w["prompt"],
        output_tokens=w["output"],
        ttft_ms=w["ttft_ms"],
        itl_ms=w["itl_ms"],
        efficiency=Efficiency(w["mfu"], w["mbu"]),
        vllm=VllmAssumptions(gpu_memory_utilization=w["gpu_memory_utilization"], max_num_seqs=w["max_num_seqs"]),
    )
    spec = p.deployment.spec
    pb = param_breakdown(spec)
    mem = p.memory
    out: dict[str, Any] = {
        "params_total": pb.total,
        "params_active": pb.active,
        "compute_params": pb.compute_params,
        "weights_bytes": p.deployment.weights.total,
        "prefill_flops": prefill_flops(spec, w["prompt"]),
        "kv_bytes_per_token": mem.kv_bytes_per_token,
        "kv_bytes_per_seq": mem.kv_bytes_per_seq,
        "activation_bytes": mem.activation_bytes,
        "kv_pool_bytes": mem.kv_pool_bytes,
        "kv_cache_tokens": mem.kv_cache_tokens,
        "max_concurrent_seqs": mem.max_concurrent_seqs,
        "fits": mem.fits,
        "warnings": list(mem.warnings),
        "slo_max_concurrency": p.slo.max_concurrency if p.slo else 0,
        "slo_limited_by": p.slo.limited_by if p.slo else None,
        "max_num_seqs": p.max_num_seqs,
        "vllm_command": p.vllm_command(),
        "notes": p.notes(),
        "sharing": [s.note for s in p.sharing()],
    }
    if p.perf is not None:
        out.update(
            {
                "concurrency": p.perf.concurrency,
                "prefill_s": p.perf.prefill.seconds,
                "decode_s": p.perf.decode.seconds,
                "ttft_s": p.perf.ttft_s,
                "itl_s": p.perf.itl_s,
                "output_tokens_per_s": p.perf.output_tokens_per_s,
                "requests_per_s": p.perf.requests_per_s,
            }
        )
    return {"input": w, "output": out}


def _manifest_case(case: dict[str, Any], plans: list[dict[str, Any]]) -> dict[str, Any]:
    w = plans[case["case"]]["input"]
    p = plan(
        w["model"],
        w["gpu"],
        tp=w["tp"],
        quant=w["quant"],
        kv_dtype=w["kv_dtype"],
        ctx=w["ctx"],
        prompt_tokens=w["prompt"],
        output_tokens=w["output"],
        ttft_ms=w["ttft_ms"],
        itl_ms=w["itl_ms"],
        efficiency=Efficiency(w["mfu"], w["mbu"]),
        vllm=VllmAssumptions(gpu_memory_utilization=w["gpu_memory_utilization"], max_num_seqs=w["max_num_seqs"]),
    )
    opts = DeployOptions(
        platform=case["platform"],
        namespace=case["namespace"],
        replicas=case["replicas"],
        model_cache_pvc=case["model_cache_pvc"],
    )
    return {"input": case, "output": {"k8s_yaml": p.k8s_yaml(opts)}}


def _parse_case(case: dict[str, Any]) -> dict[str, Any]:
    spec = spec_from_hf_config(case["config"], name=case["name"])
    pb = param_breakdown(spec)
    return {
        "input": case,
        "output": {
            "params_total": pb.total,
            "params_active": pb.active,
            "sliding_layers": [int(x) for x in spec.sliding_layers],
            "moe_layers": [int(x) for x in spec.moe_layers],
            "sliding_window": spec.sliding_window,
            "tie_word_embeddings": spec.tie_word_embeddings,
            "attention_label": spec.attention_label,
        },
    }


def _fleet_case(case: dict[str, Any]) -> dict[str, Any]:
    spec = BUNDLED_MODELS[case["model"]].spec()
    candidates = [
        FleetCandidate(get_gpu(c["gpu"]), c["tp"], c["quant"], c["kv_dtype"], c["usd"]) for c in case["candidates"]
    ]
    traffic = TrafficProfile(
        case["rps"], case["prompt"], case["output"], case["prompt_max"], case["output_max"], case["peak_factor"]
    )
    result = plan_fleet(
        spec, candidates, traffic, SloTarget(case["ttft_ms"], case["itl_ms"]), min_replicas=case.get("min_replicas", 1)
    )
    return {
        "input": case,
        "output": {
            "recommendation": result.recommendation,
            "options": [
                {
                    "label": o.candidate.label,
                    "feasible": o.feasible,
                    "max_concurrency": o.slo.max_concurrency if o.slo else 0,
                    "replicas": o.replicas,
                    "gpus": o.gpus,
                    "requests_per_s_per_replica": o.requests_per_s_per_replica,
                    "usd_per_hour": o.usd_per_hour,
                    "usd_per_million_output": o.usd_per_million_output,
                    "reason": o.reason,
                }
                for o in result.options
            ],
        },
    }


def build_vectors() -> dict[str, Any]:
    plans = [_plan_case(c) for c in PLAN_CASES]
    return {
        "_comment": "Generated by `python -m capacity_planner.vectors`. Do not edit by hand.",
        "rel_tol": 1e-9,
        "plan": plans,
        "manifests": [_manifest_case(c, plans) for c in MANIFEST_CASES],
        "parse": [_parse_case(c) for c in PARSE_CASES],
        "fleet": [_fleet_case(c) for c in FLEET_CASES],
    }


def site_files(root: Path) -> dict[Path, str]:
    """Every generated site file and its expected content."""
    data = resources.files("capacity_planner.data")
    return {
        root / "site" / "data" / "models.json": data.joinpath("models.json").read_text("utf-8"),
        root / "site" / "data" / "gpus.json": data.joinpath("gpus.json").read_text("utf-8"),
        root / "site" / "vectors.json": json.dumps(build_vectors(), indent=1) + "\n",
    }


def main() -> None:  # pragma: no cover - exercised via the staleness test
    root = Path.cwd()
    for path, text in site_files(root).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":  # pragma: no cover
    main()

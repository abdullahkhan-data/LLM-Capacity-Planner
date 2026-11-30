"""Turn a sizing result into deployment artifacts: vLLM args and Kubernetes/OpenShift YAML.

Everything here is deterministic (no timestamps, sorted nothing implicitly)
so the output can be snapshot-tested and diffed in GitOps repositories. The
static calculator ports these functions line by line (``site/planner.js``)
and the parity vectors check that both produce identical text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from capacity_planner.errors import PlannerError
from capacity_planner.gpus import GIB, GPU
from capacity_planner.memory import plan_memory
from capacity_planner.perf import Deployment
from capacity_planner.yamlgen import YamlValue, dump_all

Platform = Literal["kubernetes", "openshift"]
_NAME_RE = re.compile(r"[^a-z0-9-]+")


@dataclass(frozen=True, slots=True)
class DeployOptions:
    """Knobs for the generated manifests. Defaults are conservative starting points."""

    image: str = "vllm/vllm-openai:latest"
    platform: Platform = "kubernetes"
    namespace: str | None = None
    replicas: int = 1
    port: int = 8000
    model_cache_pvc: str | None = None
    hf_token_secret: str = "hf-token"  # noqa: S105 - Secret *name*; optional Secret with key "token"; never inlined
    mig_profile: str | None = None  # e.g. "1g.20gb": request a MIG slice instead of a full GPU

    def __post_init__(self) -> None:
        if self.replicas < 1:
            raise PlannerError("replicas must be >= 1")
        if not 0 < self.port < 65536:
            raise PlannerError("port must be in 1..65535")
        if self.platform not in ("kubernetes", "openshift"):
            raise PlannerError("platform must be 'kubernetes' or 'openshift'")


def resource_name(model_id: str) -> str:
    """A DNS-1123 label derived from the model id (``vllm-llama-3-1-8b``)."""
    base = _NAME_RE.sub("-", model_id.lower()).strip("-")
    return ("vllm-" + base)[:63].rstrip("-")


def format_float(value: float) -> str:
    """Shortest round-trip text for a float, identical in Python and JavaScript."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def vllm_args(dep: Deployment, model_ref: str, served_name: str, ctx: int, max_num_seqs: int, port: int) -> list[str]:
    """Arguments for ``vllm serve`` that reproduce the planned configuration."""
    args = [
        model_ref,
        "--served-model-name",
        served_name,
        "--tensor-parallel-size",
        str(dep.tp),
        "--max-model-len",
        str(ctx),
        "--gpu-memory-utilization",
        format_float(dep.vllm.gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(dep.vllm.max_num_batched_tokens),
    ]
    if dep.kv_bytes == 1:
        args += ["--kv-cache-dtype", "fp8"]
    if dep.quant.name == "fp8":
        args += ["--quantization", "fp8"]
    if not dep.gpu.bf16_supported:
        args += ["--dtype", "half"]
    args += ["--port", str(port)]
    return args


def vllm_command(args: list[str]) -> str:
    """Render ``vllm serve`` args as a copy-pasteable shell command, one flag per line."""
    lines = ["vllm serve " + args[0]]
    i = 1
    while i < len(args):
        lines.append(f"{args[i]} {args[i + 1]}")
        i += 2
    return " \\\n  ".join(lines) + "\n"


def deployment_notes(dep: Deployment) -> list[str]:
    """Operational notes that depend on the quantization and hardware choice."""
    notes: list[str] = []
    if dep.quant.name in ("awq", "gptq", "int8"):
        notes.append(
            f"Point the model argument at a pre-quantized {dep.quant.name.upper()} checkpoint; "
            "vLLM detects the method from its quantization_config."
        )
    if dep.quant.name == "fp8":
        notes.append("--quantization fp8 quantizes BF16 weights at load time; drop it for an FP8 checkpoint.")
    if dep.quant.name == "mxfp4":
        notes.append("MXFP4 is the native format of the gpt-oss checkpoints; no --quantization flag is needed.")
    if dep.gpu.k8s_resource == "amd.com/gpu":
        notes.append("AMD GPUs need a ROCm build of vLLM: replace the image with a ROCm vLLM image.")
    if dep.tp > 1:
        notes.append("Tensor parallelism uses NCCL over /dev/shm; the manifest mounts a memory-backed volume.")
    return notes


def _host_memory_gib(dep: Deployment) -> int:
    """Pod memory request: the full weight set (staged in page cache) plus 8 GiB of headroom."""
    return math.ceil(dep.weights.total / GIB) + 8


def k8s_manifests(
    dep: Deployment,
    model_ref: str,
    served_name: str,
    ctx: int,
    max_num_seqs: int,
    opts: DeployOptions,
) -> list[dict[str, YamlValue]]:
    """A Deployment and a ClusterIP Service for one vLLM replica set."""
    name = resource_name(served_name)
    labels: dict[str, YamlValue] = {
        "app.kubernetes.io/name": name,
        "app.kubernetes.io/component": "inference-server",
        "app.kubernetes.io/managed-by": "llm-capacity-planner",
    }
    metadata: dict[str, YamlValue] = {"name": name}
    if opts.namespace:
        metadata["namespace"] = opts.namespace
    metadata["labels"] = labels

    if opts.mig_profile:
        if dep.tp != 1:
            raise PlannerError("MIG slices cannot be combined with tensor parallelism")
        gpu_resource = f"nvidia.com/mig-{opts.mig_profile}"
    else:
        gpu_resource = dep.gpu.k8s_resource
    gpu_count = 1 if opts.mig_profile else dep.tp
    host_mem = f"{_host_memory_gib(dep)}Gi"
    cpu = str(4 * dep.tp)
    shm = f"{max(2, 4 * dep.tp)}Gi"

    pod_security: dict[str, YamlValue] = {"runAsNonRoot": True, "seccompProfile": {"type": "RuntimeDefault"}}
    if opts.platform == "kubernetes":
        # OpenShift's restricted-v2 SCC assigns the UID; vanilla Kubernetes needs one.
        pod_security = {
            "runAsNonRoot": True,
            "runAsUser": 1000,
            "runAsGroup": 1000,
            "fsGroup": 1000,
            "seccompProfile": {"type": "RuntimeDefault"},
        }

    probe = {"httpGet": {"path": "/health", "port": "http"}}
    cache_volume: dict[str, YamlValue]
    if opts.model_cache_pvc:
        cache_volume = {"name": "model-cache", "persistentVolumeClaim": {"claimName": opts.model_cache_pvc}}
    else:
        cache_volume = {"name": "model-cache", "emptyDir": {}}

    pod_spec: dict[str, YamlValue] = {}
    if dep.gpu.k8s_product_label and dep.gpu.k8s_resource == "nvidia.com/gpu":
        pod_spec["nodeSelector"] = {"nvidia.com/gpu.product": dep.gpu.k8s_product_label}
    pod_spec["tolerations"] = [{"key": dep.gpu.k8s_resource, "operator": "Exists", "effect": "NoSchedule"}]
    pod_spec["securityContext"] = pod_security
    pod_spec["terminationGracePeriodSeconds"] = 60
    pod_spec["containers"] = [
        {
            "name": "vllm",
            "image": opts.image,
            "command": ["vllm", "serve"],
            "args": vllm_args(dep, model_ref, served_name, ctx, max_num_seqs, opts.port),
            "ports": [{"name": "http", "containerPort": opts.port, "protocol": "TCP"}],
            "env": [
                {"name": "HOME", "value": "/tmp"},  # noqa: S108 - path inside the container
                {"name": "HF_HOME", "value": "/models/hf-cache"},
                {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
                {"name": "DO_NOT_TRACK", "value": "1"},
                {
                    "name": "HF_TOKEN",
                    "valueFrom": {"secretKeyRef": {"name": opts.hf_token_secret, "key": "token", "optional": True}},
                },
            ],
            "resources": {
                "requests": {"cpu": cpu, "memory": host_mem, gpu_resource: gpu_count},
                "limits": {"memory": host_mem, gpu_resource: gpu_count},
            },
            "securityContext": {
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            },
            "startupProbe": {**probe, "periodSeconds": 10, "failureThreshold": 180},
            "readinessProbe": {**probe, "periodSeconds": 10, "failureThreshold": 3},
            "livenessProbe": {**probe, "periodSeconds": 30, "timeoutSeconds": 5, "failureThreshold": 3},
            "volumeMounts": [
                {"name": "dshm", "mountPath": "/dev/shm"},  # noqa: S108 - NCCL shared memory
                {"name": "model-cache", "mountPath": "/models"},
            ],
        }
    ]
    pod_spec["volumes"] = [
        {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": shm}},
        cache_volume,
    ]

    deployment: dict[str, YamlValue] = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            **metadata,
            "annotations": {
                "capacity-planner/gpu": dep.gpu.id,
                "capacity-planner/max-model-len": str(ctx),
                "capacity-planner/max-num-seqs": str(max_num_seqs),
            },
        },
        "spec": {
            "replicas": opts.replicas,
            "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1}},
            "selector": {"matchLabels": {"app.kubernetes.io/name": name}},
            "template": {"metadata": {"labels": labels}, "spec": pod_spec},
        },
    }
    service: dict[str, YamlValue] = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": metadata,
        "spec": {
            "type": "ClusterIP",
            "selector": {"app.kubernetes.io/name": name},
            "ports": [{"name": "http", "port": opts.port, "targetPort": "http", "protocol": "TCP"}],
        },
    }
    return [deployment, service]


def k8s_yaml(
    dep: Deployment,
    model_ref: str,
    served_name: str,
    ctx: int,
    max_num_seqs: int,
    opts: DeployOptions,
) -> str:
    header = [
        f"Generated by llm-capacity-planner for {served_name} on {dep.tp}x {dep.gpu.id} ({dep.quant.name}).",
        "Review before applying: pin the image to a tested version or digest and size the model cache.",
    ]
    return dump_all(k8s_manifests(dep, model_ref, served_name, ctx, max_num_seqs, opts), header)


@dataclass(frozen=True, slots=True)
class SharingOption:
    """A way to run the model on a fraction of a GPU."""

    kind: Literal["mig", "time-slicing"]
    profile: str
    max_concurrent_seqs: int
    note: str


def sharing_options(dep: Deployment, ctx: int) -> list[SharingOption]:
    """MIG slices (smallest first) that hold the model at ``ctx``, or a time-slicing note.

    Slices are modelled as proportional fractions of memory, bandwidth and SMs.
    """
    if dep.tp != 1:
        return []
    out: list[SharingOption] = []
    gpu: GPU = dep.gpu
    for profile in sorted(gpu.mig_profiles, key=lambda p: (p.memory_eighths, p.compute_sevenths)):
        slice_gpu = gpu.mig_slice(profile)
        mem = plan_memory(dep.spec, slice_gpu, dep.quant, dep.kv_bytes, 1, ctx, dep.vllm)
        if mem.fits:
            out.append(
                SharingOption(
                    "mig",
                    profile.name,
                    mem.max_concurrent_seqs,
                    f"Fits a MIG {profile.name} slice ({profile.compute_sevenths}/7 SMs) with up to "
                    f"{mem.max_concurrent_seqs} concurrent {ctx}-token sequences; request "
                    f"nvidia.com/mig-{profile.name} (GPU operator MIG strategy 'mixed').",
                )
            )
            break
    if not gpu.mig_profiles:
        full = plan_memory(dep.spec, gpu, dep.quant, dep.kv_bytes, 1, ctx, dep.vllm)
        one_seq = full.weights_bytes + full.kv_bytes_per_seq + full.activation_bytes
        if full.fits and one_seq < 0.5 * gpu.memory_bytes:
            out.append(
                SharingOption(
                    "time-slicing",
                    "2-way",
                    0,
                    f"{gpu.id} has no MIG. The model needs {one_seq / GIB:.1f} GiB for one sequence, so two "
                    "replicas could share a GPU via time-slicing, each with --gpu-memory-utilization <= 0.45. "
                    "Time-slicing gives no memory or fault isolation.",
                )
            )
    return out

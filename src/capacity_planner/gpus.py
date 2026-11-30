"""GPU catalog (datasheet peaks, dense tensor-core TFLOPS)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

from capacity_planner.errors import PlannerError

GIB = 1024**3


@dataclass(frozen=True, slots=True)
class MigProfile:
    """A Multi-Instance GPU slice: SMs in sevenths, memory in eighths of the GPU."""

    name: str
    compute_sevenths: int
    memory_eighths: int


@dataclass(frozen=True, slots=True)
class GPU:
    id: str
    name: str
    memory_gib: float
    bandwidth_gbps: float  # GB/s (10^9 bytes per second)
    bf16_tflops: float  # dense BF16 (FP16 on GPUs without BF16)
    fp8_tflops: float | None  # dense FP8, None if unsupported
    bf16_supported: bool
    example_usd_per_hour: float
    source_url: str
    notes: str
    k8s_resource: str = "nvidia.com/gpu"
    k8s_product_label: str | None = None
    mig_profiles: tuple[MigProfile, ...] = ()

    @property
    def memory_bytes(self) -> float:
        return self.memory_gib * GIB

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.bandwidth_gbps * 1e9

    def peak_flops(self, compute: str) -> float:
        """Dense peak FLOP/s for the GEMM dtype (falls back to BF16 without FP8)."""
        if compute == "fp8" and self.fp8_tflops is not None:
            return self.fp8_tflops * 1e12
        return self.bf16_tflops * 1e12

    def mig_slice(self, profile: MigProfile) -> GPU:
        """Approximate a MIG slice as a smaller GPU (memory, bandwidth and compute scale linearly)."""
        mem_frac = profile.memory_eighths / 8
        sm_frac = profile.compute_sevenths / 7
        return GPU(
            id=f"{self.id}/{profile.name}",
            name=f"{self.name} MIG {profile.name}",
            memory_gib=self.memory_gib * mem_frac,
            bandwidth_gbps=self.bandwidth_gbps * mem_frac,
            bf16_tflops=self.bf16_tflops * sm_frac,
            fp8_tflops=None if self.fp8_tflops is None else self.fp8_tflops * sm_frac,
            bf16_supported=self.bf16_supported,
            example_usd_per_hour=self.example_usd_per_hour * sm_frac,
            source_url=self.source_url,
            notes=f"MIG slice of {self.id}",
            k8s_resource=f"nvidia.com/mig-{profile.name}",
            k8s_product_label=self.k8s_product_label,
        )


def _load() -> dict[str, GPU]:
    raw = json.loads(resources.files("capacity_planner.data").joinpath("gpus.json").read_text("utf-8"))
    return {
        g["id"]: GPU(
            id=g["id"],
            name=g["name"],
            memory_gib=float(g["memory_gib"]),
            bandwidth_gbps=float(g["bandwidth_gbps"]),
            bf16_tflops=float(g["bf16_tflops"]),
            fp8_tflops=None if g["fp8_tflops"] is None else float(g["fp8_tflops"]),
            bf16_supported=bool(g["bf16_supported"]),
            example_usd_per_hour=float(g["example_usd_per_hour"]),
            source_url=g["source_url"],
            notes=g["notes"],
            k8s_resource=g["k8s_resource"],
            k8s_product_label=g["k8s_product_label"],
            mig_profiles=tuple(
                MigProfile(m["name"], int(m["compute_sevenths"]), int(m["memory_eighths"])) for m in g["mig_profiles"]
            ),
        )
        for g in raw["gpus"]
    }


GPUS: dict[str, GPU] = _load()


def _norm(text: str) -> str:
    return text.lower().replace("-", "").replace("_", "").replace(" ", "")


_ALIASES = {"h100": "H100-SXM", "a100": "A100-80GB", "4090": "RTX-4090"}


def get_gpu(ref: str | GPU) -> GPU:
    """Look up a GPU by id, ignoring case and separators (``h100sxm`` == ``H100-SXM``)."""
    if isinstance(ref, GPU):
        return ref
    wanted = _norm(ref)
    for gpu in GPUS.values():
        if _norm(gpu.id) == wanted:
            return gpu
    if wanted in _ALIASES:
        return GPUS[_ALIASES[wanted]]
    known = ", ".join(GPUS)
    raise PlannerError(f"unknown GPU {ref!r}; choose one of: {known}")

"""Weight quantization schemes and KV-cache dtypes.

Every scheme is described by the number of bits stored per weight plus the
per-group metadata (scale and zero-point) that grouped integer formats carry.
The effective storage cost is::

    bits_per_weight = bits + (scale_bits + zero_bits) / group_size

For example AWQ/GPTQ int4 with group size 128, an fp16 scale and a packed
4-bit zero point costs ``4 + (16 + 4) / 128 = 4.15625`` bits per weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from capacity_planner.errors import PlannerError

Scope = Literal["linear", "experts"]
ComputeDtype = Literal["bf16", "fp8"]


@dataclass(frozen=True, slots=True)
class QuantScheme:
    """How decoder weights are stored and which tensor-core path runs them."""

    name: str
    bits: int
    group_size: int  # 0 means no per-group metadata
    scale_bits: int
    zero_bits: int
    scope: Scope  # which weights the scheme applies to; the rest stay 16-bit
    compute: ComputeDtype  # activation dtype for the GEMMs (W8A8 fp8 vs W*A16)
    description: str

    @property
    def bits_per_weight(self) -> float:
        """Effective storage bits per quantized weight, including group metadata."""
        if self.group_size == 0:
            return float(self.bits)
        return self.bits + (self.scale_bits + self.zero_bits) / self.group_size


QUANT_SCHEMES: dict[str, QuantScheme] = {
    "bf16": QuantScheme("bf16", 16, 0, 0, 0, "linear", "bf16", "BF16 weights (unquantized)."),
    "fp16": QuantScheme("fp16", 16, 0, 0, 0, "linear", "bf16", "FP16 weights (unquantized)."),
    "fp8": QuantScheme(
        "fp8",
        8,
        0,
        0,
        0,
        "linear",
        "fp8",
        "FP8 E4M3 weights and activations (W8A8). Per-tensor/channel scales ignored. "
        "On GPUs without FP8 tensor cores vLLM runs weight-only FP8 (W8A16).",
    ),
    "int8": QuantScheme(
        "int8",
        8,
        0,
        0,
        0,
        "linear",
        "bf16",
        "INT8 weight-only (W8A16); compute modeled at BF16/FP16 tensor-core peak.",
    ),
    "awq": QuantScheme(
        "awq",
        4,
        128,
        16,
        4,
        "linear",
        "bf16",
        "INT4 AWQ, group 128, fp16 scale + 4-bit zero point per group (W4A16).",
    ),
    "gptq": QuantScheme(
        "gptq",
        4,
        128,
        16,
        4,
        "linear",
        "bf16",
        "INT4 GPTQ, group 128, fp16 scale + 4-bit zero point per group (W4A16); act-order g_idx (<0.1%) ignored.",
    ),
    "mxfp4": QuantScheme(
        "mxfp4",
        4,
        32,
        8,
        0,
        "experts",
        "bf16",
        "MXFP4 (OCP microscaling): 4-bit values with a shared 8-bit exponent per 32. "
        "Applied to MoE expert weights only, as in the gpt-oss checkpoints.",
    ),
}

QUANT_ALIASES: dict[str, str] = {
    "int4": "awq",
    "int4-awq": "awq",
    "int4_awq": "awq",
    "int4-gptq": "gptq",
    "int4_gptq": "gptq",
    "fp8-w8a8": "fp8",
    "float16": "fp16",
    "bfloat16": "bf16",
    "auto": "bf16",
}

KV_DTYPE_BYTES: dict[str, int] = {
    "auto": 2,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}


def get_quant(name: str) -> QuantScheme:
    """Look up a quantization scheme by name or alias (case-insensitive)."""
    key = name.strip().lower()
    key = QUANT_ALIASES.get(key, key)
    try:
        return QUANT_SCHEMES[key]
    except KeyError:
        known = ", ".join(sorted(QUANT_SCHEMES))
        raise PlannerError(f"unknown quantization {name!r}; choose one of: {known}") from None


def kv_dtype_bytes(name: str) -> int:
    """Bytes per KV-cache element for a vLLM ``--kv-cache-dtype`` value."""
    key = name.strip().lower()
    try:
        return KV_DTYPE_BYTES[key]
    except KeyError:
        known = ", ".join(sorted(KV_DTYPE_BYTES))
        raise PlannerError(f"unknown KV-cache dtype {name!r}; choose one of: {known}") from None

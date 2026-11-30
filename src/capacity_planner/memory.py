"""Weight and KV-cache memory, and vLLM-style GPU memory accounting.

All byte counts in this module are *per GPU* of a tensor-parallel group unless
the name says otherwise. See ``docs/methodology.md`` for derivations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from capacity_planner.errors import PlannerError
from capacity_planner.gpus import GIB, GPU
from capacity_planner.models import ModelSpec, param_breakdown
from capacity_planner.quant import QuantScheme

ACT_BYTES = 2  # activations are BF16/FP16
LOGIT_BYTES = 4  # the sampler works on FP32 logits


# ---------------------------------------------------------------------------- weights


@dataclass(frozen=True, slots=True)
class WeightBytes:
    """Weight storage for the whole model (all TP ranks together)."""

    total: float
    embedding: float
    lm_head: float
    routed_experts: float

    def decode_read(self, spec: ModelSpec, batch: int) -> float:
        """Bytes of weights streamed from HBM for one decode step of ``batch`` tokens.

        The input embedding is a row gather, so an untied embedding table is
        not read. For MoE layers we read only the experts that at least one
        token in the batch routes to; with uniform routing the expected
        fraction of experts touched is ``1 - (1 - k/E) ** batch``.
        """
        unread_embedding = self.embedding if self.lm_head > 0 else 0.0
        return self.total - unread_embedding - self.routed_experts + self.routed_experts * expert_fraction(spec, batch)


def expert_fraction(spec: ModelSpec, tokens: int) -> float:
    """Expected fraction of routed experts activated by ``tokens`` tokens (uniform routing)."""
    if not spec.is_moe or tokens <= 0:
        return 0.0 if spec.is_moe else 1.0
    return 1.0 - (1.0 - spec.experts_per_token / spec.num_experts) ** tokens


def weight_bytes(spec: ModelSpec, quant: QuantScheme) -> WeightBytes:
    """Bytes needed to store the weights under ``quant``.

    Quantized: linear layers inside decoder blocks (``scope='linear'``) or just
    the MoE experts (``scope='experts'``). Embeddings, LM head, router, norms
    and biases stay at 16 bits, matching how AWQ/GPTQ/FP8 checkpoints are
    produced for vLLM.
    """
    p = param_breakdown(spec)
    q_bytes = quant.bits_per_weight / 8
    if quant.scope == "linear":
        quantized = p.attention + p.dense_mlp + p.routed_experts + p.shared_experts
    else:
        quantized = p.routed_experts + p.shared_experts
    unquantized = p.total - quantized
    return WeightBytes(
        total=quantized * q_bytes + unquantized * 2,
        embedding=p.embedding * 2.0,
        lm_head=p.lm_head * 2.0,
        routed_experts=p.routed_experts * q_bytes,
    )


# --------------------------------------------------------------------------- KV cache


def validate_tp(spec: ModelSpec, tp: int) -> None:
    """Reject tensor-parallel sizes vLLM would refuse."""
    if tp < 1:
        raise PlannerError("tensor-parallel size must be >= 1")
    if spec.num_heads % tp != 0:
        raise PlannerError(f"num_attention_heads={spec.num_heads} is not divisible by tp={tp}")
    if spec.attention == "standard":
        kv = spec.num_kv_heads
        if kv % tp != 0 and tp % kv != 0:
            raise PlannerError(f"num_key_value_heads={kv} and tp={tp}: one must divide the other")


def kv_elements_per_token_per_layer(spec: ModelSpec, tp: int = 1) -> int:
    """KV-cache elements one token occupies in one layer on one GPU.

    * Standard/GQA: ``2 (K and V) x kv_heads_per_rank x head_dim``. KV heads are
      split across TP ranks; when ``tp > kv_heads`` vLLM replicates them so each
      rank holds one.
    * MLA: the compressed latent ``kv_lora_rank`` plus the decoupled RoPE key
      ``qk_rope_head_dim``. vLLM does not shard the latent across TP ranks, so
      every rank stores the full cache.
    """
    if spec.attention == "mla":
        return spec.kv_lora_rank + spec.qk_rope_head_dim
    kv_per_rank = spec.num_kv_heads // tp if spec.num_kv_heads >= tp else 1
    return 2 * kv_per_rank * spec.head_dim


def kv_bytes_per_token(spec: ModelSpec, kv_bytes: int, tp: int = 1) -> int:
    """KV bytes per token across all layers on one GPU (no sliding-window savings)."""
    return spec.num_layers * kv_elements_per_token_per_layer(spec, tp) * kv_bytes


def kv_bytes_for_context(spec: ModelSpec, tokens: float, kv_bytes: int, tp: int = 1) -> float:
    """Exact KV bytes one sequence of ``tokens`` tokens holds on one GPU.

    Sliding-window layers keep at most ``sliding_window`` tokens.
    """
    per_layer = kv_elements_per_token_per_layer(spec, tp) * kv_bytes
    n_sliding = spec.num_sliding_layers
    n_full = spec.num_layers - n_sliding
    kept = min(tokens, spec.sliding_window) if n_sliding else 0.0
    return per_layer * (n_full * tokens + n_sliding * kept)


def kv_bytes_per_sequence(spec: ModelSpec, ctx: int, kv_bytes: int, tp: int, block_size: int) -> int:
    """KV bytes vLLM's paged allocator reserves for one sequence of ``ctx`` tokens.

    Full-attention layers need ``ceil(ctx / block_size)`` blocks; sliding-window
    layers need at most ``ceil(window / block_size) + 1`` (the window can
    straddle a block boundary).
    """
    per_layer = kv_elements_per_token_per_layer(spec, tp) * kv_bytes
    blocks_full = math.ceil(ctx / block_size)
    n_sliding = spec.num_sliding_layers
    n_full = spec.num_layers - n_sliding
    blocks_sliding = min(blocks_full, math.ceil(spec.sliding_window / block_size) + 1) if n_sliding else 0
    return per_layer * block_size * (n_full * blocks_full + n_sliding * blocks_sliding)


# ------------------------------------------------------------------ vLLM accounting


@dataclass(frozen=True, slots=True)
class VllmAssumptions:
    """Serving-engine knobs and overheads. Defaults follow vLLM where it has one.

    ``max_num_seqs`` and ``max_num_batched_tokens`` defaults in vLLM depend on
    the GPU and entry point; 256 / 8192 are typical. ``cuda_graph_gib`` and
    ``non_torch_gib`` are rough planning allowances, not measured values: check
    the "Memory profiling takes ..." line in your vLLM logs and override them.
    """

    gpu_memory_utilization: float = 0.90
    block_size: int = 16
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    cuda_graph_gib: float = 0.5
    non_torch_gib: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise PlannerError("gpu_memory_utilization must be in (0, 1]")
        if self.block_size < 1 or self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise PlannerError("block_size, max_num_seqs and max_num_batched_tokens must be >= 1")
        if self.cuda_graph_gib < 0 or self.non_torch_gib < 0:
            raise PlannerError("overhead allowances must be >= 0")


def activation_peak_bytes(spec: ModelSpec, tp: int, a: VllmAssumptions) -> float:
    """Estimated peak activation memory during vLLM's profiling forward pass.

    vLLM measures this empirically with a dummy batch of
    ``max_num_batched_tokens`` tokens. We approximate the largest live tensors
    per token: residual + normed hidden (``2h``), the QKV projection output,
    and the gated-MLP intermediate (``2 x ffn``, sharded by TP), in BF16; plus
    FP32 logits for ``max_num_seqs`` sampled rows.
    """
    if spec.attention == "mla":
        attn_width = spec.num_heads * (spec.qk_head_dim + spec.value_head_dim)
    else:
        attn_width = (spec.num_heads + 2 * spec.num_kv_heads) * spec.head_dim
    moe_width = spec.experts_per_token * spec.moe_intermediate_size
    moe_width += spec.num_shared_experts * spec.moe_intermediate_size + spec.shared_expert_intermediate_size
    dense_width = spec.intermediate_size if spec.num_moe_layers < spec.num_layers else 0
    ffn_width = max(dense_width, moe_width)
    per_token = ACT_BYTES * (2 * spec.hidden_size + (attn_width + 2 * ffn_width) / tp)
    logits = a.max_num_seqs * spec.vocab_size * LOGIT_BYTES
    return a.max_num_batched_tokens * per_token + logits


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """Per-GPU memory budget for one tensor-parallel replica."""

    gpu_total_bytes: float
    reserved_bytes: float  # (1 - gpu_memory_utilization) x total
    weights_bytes: float
    activation_bytes: float
    cuda_graph_bytes: float
    non_torch_bytes: float
    kv_pool_bytes: float  # may be negative: the model does not fit
    kv_bytes_per_token: int
    kv_bytes_per_seq: int
    kv_cache_tokens: int  # what vLLM logs as "GPU KV cache size: N tokens"
    max_concurrent_seqs: int  # full-length sequences that fit in the KV pool
    ctx: int
    tp: int
    warnings: tuple[str, ...] = field(default=())

    @property
    def fits(self) -> bool:
        """True when at least one full-context sequence fits next to the weights."""
        return self.max_concurrent_seqs >= 1

    def kv_used_bytes(self, concurrency: int) -> float:
        return min(concurrency, max(self.max_concurrent_seqs, 0)) * float(self.kv_bytes_per_seq)

    def breakdown(self, concurrency: int) -> dict[str, float]:
        """Per-GPU bytes by category; sums to ``gpu_total_bytes`` when the model fits."""
        kv_used = self.kv_used_bytes(concurrency)
        used = self.weights_bytes + self.activation_bytes + self.cuda_graph_bytes + self.non_torch_bytes
        return {
            "weights": self.weights_bytes,
            "kv_cache": kv_used,
            "activations": self.activation_bytes,
            "cuda_graphs+runtime": self.cuda_graph_bytes + self.non_torch_bytes,
            "kv_free": max(self.kv_pool_bytes - kv_used, 0.0),
            "reserved": self.reserved_bytes,
            "overcommit": max(used - (self.gpu_total_bytes - self.reserved_bytes), 0.0),
        }


def plan_memory(
    spec: ModelSpec,
    gpu: GPU,
    quant: QuantScheme,
    kv_bytes: int,
    tp: int,
    ctx: int,
    assumptions: VllmAssumptions | None = None,
) -> MemoryPlan:
    """Replicate vLLM's startup arithmetic: budget - weights - activations - overheads = KV pool."""
    a = assumptions or VllmAssumptions()
    validate_tp(spec, tp)
    if ctx < 1:
        raise PlannerError("context length must be >= 1")
    warnings: list[str] = []
    if spec.max_position_embeddings and ctx > spec.max_position_embeddings:
        warnings.append(f"ctx {ctx} exceeds the model's max_position_embeddings {spec.max_position_embeddings}")
    # bf16_supported doubles as "compute capability >= 8.0" (Ampere+): only pre-Ampere parts lack BF16.
    if quant.name in ("fp8", "mxfp4") and not gpu.bf16_supported:
        warnings.append(
            f"{gpu.id} is pre-Ampere: vLLM's {quant.name} kernels need compute capability 8.0+, "
            "so this configuration will not load; use awq/gptq or fp16"
        )
    elif quant.compute == "fp8" and gpu.fp8_tflops is None:
        warnings.append(f"{gpu.id} has no FP8 tensor cores: vLLM runs FP8 weight-only (W8A16), modeled at FP16 peak")
    if quant.scope == "experts" and not spec.is_moe:
        warnings.append(f"{quant.name} applies to MoE expert weights only; this model is dense, so weights stay 16-bit")
    if quant.name == "bf16" and not gpu.bf16_supported:
        warnings.append(f"{gpu.id} does not support BF16; weights load as FP16 (same size)")

    total = gpu.memory_bytes
    weights = weight_bytes(spec, quant).total / tp
    activation = activation_peak_bytes(spec, tp, a)
    cuda_graph = a.cuda_graph_gib * GIB
    non_torch = a.non_torch_gib * GIB
    pool = a.gpu_memory_utilization * total - weights - activation - cuda_graph - non_torch

    per_token = kv_bytes_per_token(spec, kv_bytes, tp)
    per_seq = kv_bytes_per_sequence(spec, ctx, kv_bytes, tp, a.block_size)
    if pool > 0:
        cache_tokens = math.floor(pool / (a.block_size * per_token)) * a.block_size
        max_seqs = math.floor(pool / per_seq)
    else:
        cache_tokens = 0
        max_seqs = 0
    if pool <= 0:
        warnings.append("weights and overheads exceed the memory budget: increase tp, quantize, or pick a larger GPU")
    elif max_seqs < 1:
        warnings.append(f"KV pool cannot hold one {ctx}-token sequence: lower ctx or use an fp8 KV cache")
    return MemoryPlan(
        gpu_total_bytes=total,
        reserved_bytes=(1 - a.gpu_memory_utilization) * total,
        weights_bytes=weights,
        activation_bytes=activation,
        cuda_graph_bytes=cuda_graph,
        non_torch_bytes=non_torch,
        kv_pool_bytes=pool,
        kv_bytes_per_token=per_token,
        kv_bytes_per_seq=per_seq,
        kv_cache_tokens=cache_tokens,
        max_concurrent_seqs=max_seqs,
        ctx=ctx,
        tp=tp,
        warnings=tuple(warnings),
    )

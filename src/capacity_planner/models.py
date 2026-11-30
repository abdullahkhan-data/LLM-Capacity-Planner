"""Model architecture specs parsed from Hugging Face ``config.json`` files.

Supported families: dense decoder-only transformers with gated MLPs (Llama,
Qwen2/3, Mistral, Phi-3/4, Gemma 2/3), grouped-query attention, multi-head
latent attention (DeepSeek-V2/V3), sliding-window / hybrid local-global
attention (Mistral v0.1, Gemma 2/3, gpt-oss) and mixture-of-experts layers
(Mixtral, Qwen-MoE, DeepSeek, gpt-oss).

Parameter counts are derived from the architecture rather than trusted from
model cards, so they double as a self-check on the parser (see the golden
tests).
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from capacity_planner.errors import PlannerError

AttentionKind = Literal["standard", "mla"]

# Model types whose HF config class defaults ``tie_word_embeddings`` to True.
_TIED_BY_DEFAULT = ("gemma",)
# Model types with a bias on the q/k/v projections that is not exposed in config.
_QKV_BIAS_TYPES = frozenset({"qwen2", "qwen2_moe"})
# Model types with per-head RMSNorm on queries and keys.
_QK_NORM_TYPES = frozenset({"qwen3", "qwen3_moe", "gemma3", "gemma3_text", "olmo2"})
# Model types with four RMSNorms per layer (pre/post attention and MLP).
_FOUR_NORM_TYPES = frozenset({"gemma2", "gemma3", "gemma3_text"})


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Architecture facts needed for memory and FLOP accounting."""

    name: str
    model_type: str
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    max_position_embeddings: int
    attention: AttentionKind
    # Multi-head latent attention (DeepSeek-V2/V3); zero when not MLA.
    q_lora_rank: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int
    # Sliding window: per-layer flags plus the window length (0 = none).
    sliding_window: int
    sliding_layers: tuple[bool, ...]
    # Mixture of experts (num_experts == 0 means dense).
    num_experts: int
    experts_per_token: int
    moe_intermediate_size: int
    num_shared_experts: int
    shared_expert_intermediate_size: int
    moe_layers: tuple[bool, ...]
    # Small details that only matter for exact parameter counts.
    qkv_bias: bool
    o_bias: bool
    qk_norm: bool
    norms_per_layer: int

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def num_moe_layers(self) -> int:
        return sum(self.moe_layers)

    @property
    def num_sliding_layers(self) -> int:
        return sum(self.sliding_layers)

    @property
    def qk_head_dim(self) -> int:
        """Query/key width per head used in the attention score product."""
        if self.attention == "mla":
            return self.qk_nope_head_dim + self.qk_rope_head_dim
        return self.head_dim

    @property
    def value_head_dim(self) -> int:
        return self.v_head_dim if self.attention == "mla" else self.head_dim

    @property
    def attention_label(self) -> str:
        if self.attention == "mla":
            base = "MLA"
        elif self.num_kv_heads == 1:
            base = "MQA"
        elif self.num_kv_heads < self.num_heads:
            base = "GQA"
        else:
            base = "MHA"
        if self.num_sliding_layers == self.num_layers:
            return f"{base} + SWA({self.sliding_window})"
        if self.num_sliding_layers:
            return f"{base} + hybrid SWA({self.sliding_window}) {self.num_sliding_layers}/{self.num_layers}"
        return base


@dataclass(frozen=True, slots=True)
class ParamBreakdown:
    """Parameter counts by component. ``routed_experts`` counts all experts."""

    embedding: int
    lm_head: int
    attention: int  # linear projection weights of the attention blocks
    dense_mlp: int  # MLP weights of non-MoE layers
    routed_experts: int
    routed_experts_active: int  # weights of the experts one token passes through
    shared_experts: int
    router: int
    other: int  # norms and biases

    @property
    def total(self) -> int:
        return (
            self.embedding
            + self.lm_head
            + self.attention
            + self.dense_mlp
            + self.routed_experts
            + self.shared_experts
            + self.router
            + self.other
        )

    @property
    def active(self) -> int:
        """Parameters touched by one token (MoE: only its top-k experts)."""
        return self.total - self.routed_experts + self.routed_experts_active

    @property
    def compute_params(self) -> int:
        """Parameters that participate in matmuls for one token.

        The input embedding is a table lookup (no FLOPs); the output projection
        is a ``hidden x vocab`` matmul whether or not it is tied to the embedding.
        """
        lm_head_matmul = self.embedding if self.lm_head == 0 else self.lm_head
        return self.active - self.embedding - self.lm_head + lm_head_matmul


# --------------------------------------------------------------------------- parsing


def _get_int(cfg: Mapping[str, Any], *keys: str, default: int | None = None) -> int:
    for key in keys:
        value = cfg.get(key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise PlannerError(f"config field {key!r} must be a number, got {value!r}")
            if int(value) != value:
                raise PlannerError(f"config field {key!r} must be an integer, got {value!r}")
            return int(value)
    if default is None:
        raise PlannerError(f"config.json is missing required field {keys[0]!r}")
    return default


def _layer_flags_sliding(cfg: Mapping[str, Any], model_type: str, num_layers: int) -> tuple[bool, ...]:
    window = cfg.get("sliding_window")
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list):
        if len(layer_types) != num_layers:
            raise PlannerError("layer_types length does not match num_hidden_layers")
        flags = []
        for kind in layer_types:
            if kind == "sliding_attention":
                flags.append(True)
            elif kind == "full_attention":
                flags.append(False)
            else:
                raise PlannerError(f"unsupported layer type {kind!r} (only full/sliding attention)")
        if any(flags) and not window:
            raise PlannerError("layer_types has sliding layers but sliding_window is not set")
        return tuple(flags)
    if not window:
        return (False,) * num_layers
    if model_type == "gemma2":
        # HF Gemma2: even-indexed layers use the sliding window.
        return tuple(i % 2 == 0 for i in range(num_layers))
    pattern = cfg.get("sliding_window_pattern")
    if isinstance(pattern, int) and pattern > 0:
        # Gemma3 / Cohere2: every `pattern`-th layer is global.
        return tuple((i + 1) % pattern != 0 for i in range(num_layers))
    use_sw = cfg.get("use_sliding_window")
    if use_sw is False:
        return (False,) * num_layers
    if use_sw is True and "max_window_layers" in cfg:
        # HF Qwen2 semantics: layers at index >= max_window_layers use SWA.
        first = _get_int(cfg, "max_window_layers")
        return tuple(i >= first for i in range(num_layers))
    return (True,) * num_layers  # e.g. Mistral-7B-v0.1


def _moe_layer_flags(cfg: Mapping[str, Any], num_layers: int) -> tuple[bool, ...]:
    if "first_k_dense_replace" in cfg or "moe_layer_freq" in cfg:
        first_dense = _get_int(cfg, "first_k_dense_replace", default=0)
        freq = _get_int(cfg, "moe_layer_freq", default=1)
        return tuple(i >= first_dense and i % freq == 0 for i in range(num_layers))
    if "decoder_sparse_step" in cfg or "mlp_only_layers" in cfg:
        step = _get_int(cfg, "decoder_sparse_step", default=1)
        raw_only = cfg.get("mlp_only_layers") or []
        if not isinstance(raw_only, list):
            raise PlannerError("mlp_only_layers must be a list")
        only = {int(i) for i in raw_only}
        return tuple(i not in only and (i + 1) % step == 0 for i in range(num_layers))
    return (True,) * num_layers


def spec_from_hf_config(cfg: Mapping[str, Any], name: str = "custom") -> ModelSpec:
    """Build a :class:`ModelSpec` from a Hugging Face ``config.json`` mapping.

    Multimodal configs with a ``text_config`` section are reduced to their text
    decoder (vision/audio towers are not counted).
    """
    text = cfg.get("text_config")
    if isinstance(text, Mapping):
        cfg = {**{k: v for k, v in cfg.items() if k != "text_config"}, **text}
    model_type = str(cfg.get("model_type", "unknown"))

    hidden = _get_int(cfg, "hidden_size", "d_model", "n_embd")
    layers = _get_int(cfg, "num_hidden_layers", "n_layer", "num_layers")
    heads = _get_int(cfg, "num_attention_heads", "n_head")
    kv_heads = _get_int(cfg, "num_key_value_heads", default=heads)
    head_dim = _get_int(cfg, "head_dim", default=hidden // heads if heads else 0)
    vocab = _get_int(cfg, "vocab_size")
    max_pos = _get_int(cfg, "max_position_embeddings", default=0)

    if min(hidden, layers, heads, kv_heads, head_dim, vocab) <= 0:
        raise PlannerError("config.json has non-positive core dimensions")
    if heads % kv_heads != 0:
        raise PlannerError("num_attention_heads must be a multiple of num_key_value_heads")

    tied_default = model_type.startswith(_TIED_BY_DEFAULT)
    tie_raw = cfg.get("tie_word_embeddings")
    tie = tied_default if tie_raw is None else bool(tie_raw)

    # Multi-head latent attention.
    kv_lora = _get_int(cfg, "kv_lora_rank", default=0)
    attention: AttentionKind = "mla" if kv_lora > 0 else "standard"
    q_lora = _get_int(cfg, "q_lora_rank", default=0) if attention == "mla" else 0
    rope_dim = _get_int(cfg, "qk_rope_head_dim", default=0) if attention == "mla" else 0
    nope_dim = _get_int(cfg, "qk_nope_head_dim", default=0) if attention == "mla" else 0
    v_dim = _get_int(cfg, "v_head_dim", default=0) if attention == "mla" else 0
    if attention == "mla" and min(rope_dim, nope_dim, v_dim) <= 0:
        raise PlannerError("MLA config needs qk_rope_head_dim, qk_nope_head_dim and v_head_dim")

    # Mixture of experts.
    num_experts = _get_int(cfg, "n_routed_experts", "num_local_experts", "num_experts", default=0)
    if num_experts > 0:
        top_k = _get_int(cfg, "num_experts_per_tok", "experts_per_token", "moe_topk")
        if not 0 < top_k <= num_experts:
            raise PlannerError("num_experts_per_tok must be between 1 and the number of experts")
        moe_inter = _get_int(cfg, "moe_intermediate_size", "intermediate_size")
        n_shared = _get_int(cfg, "n_shared_experts", default=0)
        shared_inter = _get_int(cfg, "shared_expert_intermediate_size", default=0)
        moe_layers = _moe_layer_flags(cfg, layers)
    else:
        top_k = moe_inter = n_shared = shared_inter = 0
        moe_layers = (False,) * layers
    has_dense_layers = not all(moe_layers)
    inter = _get_int(cfg, "intermediate_size", "ffn_dim", default=0 if not has_dense_layers else None)

    sliding = _layer_flags_sliding(cfg, model_type, layers)
    window = _get_int(cfg, "sliding_window", default=0) if any(sliding) else 0

    attention_bias = bool(cfg.get("attention_bias", False))
    return ModelSpec(
        name=name,
        model_type=model_type,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=tie,
        max_position_embeddings=max_pos,
        attention=attention,
        q_lora_rank=q_lora,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=rope_dim,
        qk_nope_head_dim=nope_dim,
        v_head_dim=v_dim,
        sliding_window=window,
        sliding_layers=sliding,
        num_experts=num_experts,
        experts_per_token=top_k,
        moe_intermediate_size=moe_inter,
        num_shared_experts=n_shared,
        shared_expert_intermediate_size=shared_inter,
        moe_layers=moe_layers,
        qkv_bias=attention_bias or model_type in _QKV_BIAS_TYPES,
        o_bias=attention_bias,
        qk_norm=model_type in _QK_NORM_TYPES,
        norms_per_layer=4 if model_type in _FOUR_NORM_TYPES else 2,
    )


# ------------------------------------------------------------------- parameter count


def param_breakdown(spec: ModelSpec) -> ParamBreakdown:
    """Count parameters per component from the architecture.

    Assumes gated MLPs (SwiGLU/GeGLU: gate, up and down projections), which
    covers every bundled model.
    """
    h = spec.hidden_size
    n_layers = spec.num_layers

    if spec.attention == "mla":
        heads = spec.num_heads
        qk = spec.qk_nope_head_dim + spec.qk_rope_head_dim
        if spec.q_lora_rank:
            q_proj = h * spec.q_lora_rank + spec.q_lora_rank * heads * qk
        else:
            q_proj = h * heads * qk
        kv_a = h * (spec.kv_lora_rank + spec.qk_rope_head_dim)
        kv_b = spec.kv_lora_rank * heads * (spec.qk_nope_head_dim + spec.v_head_dim)
        o_proj = heads * spec.v_head_dim * h
        attn_per_layer = q_proj + kv_a + kv_b + o_proj
        attn_other = spec.kv_lora_rank + spec.q_lora_rank  # latent RMSNorms
    else:
        q_dim = spec.num_heads * spec.head_dim
        kv_dim = spec.num_kv_heads * spec.head_dim
        attn_per_layer = h * q_dim + 2 * h * kv_dim + q_dim * h
        attn_other = 0
        if spec.qkv_bias:
            attn_other += q_dim + 2 * kv_dim
        if spec.o_bias:
            attn_other += h
        if spec.qk_norm:
            attn_other += 2 * spec.head_dim

    n_moe = spec.num_moe_layers
    n_dense = n_layers - n_moe
    per_expert = 3 * h * spec.moe_intermediate_size
    shared_per_layer = spec.num_shared_experts * per_expert
    if spec.shared_expert_intermediate_size:
        # Qwen2-MoE style: one shared expert of its own width plus a scalar gate.
        shared_per_layer += 3 * h * spec.shared_expert_intermediate_size + h

    embedding = spec.vocab_size * h
    other = n_layers * (spec.norms_per_layer * h + attn_other) + h  # + final norm
    return ParamBreakdown(
        embedding=embedding,
        lm_head=0 if spec.tie_word_embeddings else embedding,
        attention=n_layers * attn_per_layer,
        dense_mlp=n_dense * 3 * h * spec.intermediate_size,
        routed_experts=n_moe * spec.num_experts * per_expert,
        routed_experts_active=n_moe * spec.experts_per_token * per_expert,
        shared_experts=n_moe * shared_per_layer,
        router=n_moe * spec.num_experts * h,
        other=other,
    )


# ------------------------------------------------------------------ bundled models


@dataclass(frozen=True, slots=True)
class BundledModel:
    id: str
    hf_repo: str
    source_url: str
    notes: str
    config: Mapping[str, Any]

    def spec(self) -> ModelSpec:
        return spec_from_hf_config(self.config, name=self.id)


def _load_bundled() -> dict[str, BundledModel]:
    raw = json.loads(resources.files("capacity_planner.data").joinpath("models.json").read_text("utf-8"))
    out: dict[str, BundledModel] = {}
    for item in raw["models"]:
        out[item["id"]] = BundledModel(
            id=item["id"],
            hf_repo=item["hf_repo"],
            source_url=item["source_url"],
            notes=item["notes"],
            config=item["config"],
        )
    return out


BUNDLED_MODELS: dict[str, BundledModel] = _load_bundled()

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def fetch_hf_config(repo: str, revision: str = "main", timeout: float = 20.0) -> dict[str, Any]:
    """Download ``config.json`` of a public, non-gated Hugging Face repository."""
    if not _HF_REPO_RE.match(repo) or ".." in repo:
        raise PlannerError(f"not a valid Hugging Face repo id: {repo!r}")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
    request = urllib.request.Request(url, headers={"User-Agent": "llm-capacity-planner"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https host)
            data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    except OSError as exc:  # URLError/HTTPError subclass OSError
        raise PlannerError(f"could not fetch {url} ({exc}); gated repos need a local config.json instead") from exc
    return data


def load_model(ref: str) -> ModelSpec:
    """Resolve a model reference.

    ``ref`` may be a bundled id (``llama-3.1-8b``), the Hugging Face repo of a
    bundled model, a path to a local ``config.json``, or ``hf:org/name`` to
    fetch a public config from the Hub.
    """
    key = ref.strip()
    if key.lower() in BUNDLED_MODELS:
        return BUNDLED_MODELS[key.lower()].spec()
    for model in BUNDLED_MODELS.values():
        if model.hf_repo.lower() == key.lower():
            return model.spec()
    if key.startswith("hf:"):
        repo = key[3:]
        return spec_from_hf_config(fetch_hf_config(repo), name=repo)
    path = Path(key)
    if path.is_dir():
        path = path / "config.json"
    if path.is_file():
        try:
            cfg = json.loads(path.read_text("utf-8"))
        except json.JSONDecodeError as exc:
            raise PlannerError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(cfg, dict):
            raise PlannerError(f"{path} does not contain a JSON object")
        return spec_from_hf_config(cfg, name=path.parent.name or path.stem)
    known = ", ".join(sorted(BUNDLED_MODELS))
    raise PlannerError(f"unknown model {ref!r}: not a bundled id ({known}), config path, or hf:org/name")

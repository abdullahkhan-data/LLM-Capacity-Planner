from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from capacity_planner import BUNDLED_MODELS, PlannerError, load_model, param_breakdown, spec_from_hf_config
from capacity_planner import models as models_mod

BASE: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 1000,
}


def test_all_bundled_models_parse() -> None:
    assert len(BUNDLED_MODELS) >= 12
    for model in BUNDLED_MODELS.values():
        spec = model.spec()
        assert param_breakdown(spec).total > 0
        assert model.source_url.startswith("https://huggingface.co/")


def test_defaults_and_head_dim() -> None:
    spec = spec_from_hf_config(BASE)
    assert spec.head_dim == 32
    assert spec.tie_word_embeddings is False
    assert spec.attention_label == "GQA"
    assert spec_from_hf_config({**BASE, "num_key_value_heads": 8}).attention_label == "MHA"
    assert spec_from_hf_config({**BASE, "num_key_value_heads": 1}).attention_label == "MQA"
    assert spec_from_hf_config({k: v for k, v in BASE.items() if k != "num_key_value_heads"}).num_kv_heads == 8


def test_gemma_ties_embeddings_by_default() -> None:
    assert spec_from_hf_config({**BASE, "model_type": "gemma2"}).tie_word_embeddings is True


def test_text_config_is_merged() -> None:
    spec = spec_from_hf_config({"model_type": "wrapper", "text_config": BASE})
    assert spec.hidden_size == 256
    assert spec.model_type == "llama"


def test_sliding_window_variants() -> None:
    assert spec_from_hf_config({**BASE, "sliding_window": 64}).sliding_layers == (True,) * 4
    assert spec_from_hf_config({**BASE, "sliding_window": 64, "use_sliding_window": False}).num_sliding_layers == 0
    qwen = spec_from_hf_config({**BASE, "sliding_window": 64, "use_sliding_window": True, "max_window_layers": 3})
    assert qwen.sliding_layers == (False, False, False, True)
    gemma2 = spec_from_hf_config({**BASE, "model_type": "gemma2", "sliding_window": 64})
    assert gemma2.sliding_layers == (True, False, True, False)
    pattern = spec_from_hf_config({**BASE, "num_hidden_layers": 6, "sliding_window": 64, "sliding_window_pattern": 3})
    assert pattern.sliding_layers == (True, True, False, True, True, False)
    typed = spec_from_hf_config(
        {**BASE, "sliding_window": 64, "layer_types": ["full_attention", "sliding_attention"] * 2}
    )
    assert typed.sliding_layers == (False, True, False, True)
    assert "hybrid SWA(64) 2/4" in typed.attention_label
    assert spec_from_hf_config({**BASE, "sliding_window": 64}).attention_label == "GQA + SWA(64)"


@pytest.mark.parametrize(
    "bad",
    [
        {**BASE, "layer_types": ["full_attention"]},
        {**BASE, "layer_types": ["linear_attention"] * 4},
        {**BASE, "layer_types": ["sliding_attention"] * 4},
        {**BASE, "num_key_value_heads": 3},
        {**BASE, "hidden_size": 0},
        {**BASE, "hidden_size": "big"},
        {**BASE, "hidden_size": 12.5},
        {k: v for k, v in BASE.items() if k != "vocab_size"},
        {**BASE, "kv_lora_rank": 16},
        {**BASE, "num_local_experts": 4, "num_experts_per_tok": 5},
        {**BASE, "num_experts": 4, "num_experts_per_tok": 1, "mlp_only_layers": 3},
    ],
)
def test_invalid_configs_raise(bad: dict[str, Any]) -> None:
    with pytest.raises(PlannerError):
        spec_from_hf_config(bad)


def test_moe_layer_selection() -> None:
    ds = spec_from_hf_config(
        {**BASE, "num_experts": 4, "num_experts_per_tok": 1, "first_k_dense_replace": 1, "moe_layer_freq": 2}
    )
    assert ds.moe_layers == (False, False, True, False)
    qwen = spec_from_hf_config(
        {**BASE, "num_experts": 4, "num_experts_per_tok": 1, "decoder_sparse_step": 2, "mlp_only_layers": [3]}
    )
    assert qwen.moe_layers == (False, True, False, False)
    shared = spec_from_hf_config(
        {**BASE, "num_experts": 4, "num_experts_per_tok": 2, "shared_expert_intermediate_size": 128}
    )
    p = param_breakdown(shared)
    assert p.shared_experts == 4 * (3 * 256 * 128 + 256)
    assert p.active < p.total


def test_mla_without_q_lora() -> None:
    spec = spec_from_hf_config(
        {
            **BASE,
            "kv_lora_rank": 64,
            "q_lora_rank": None,
            "qk_rope_head_dim": 16,
            "qk_nope_head_dim": 32,
            "v_head_dim": 32,
        }
    )
    assert spec.attention == "mla"
    assert spec.attention_label == "MLA"
    assert spec.qk_head_dim == 48
    assert spec.value_head_dim == 32
    assert param_breakdown(spec).attention == 4 * (256 * 8 * 48 + 256 * 80 + 64 * 8 * 64 + 8 * 32 * 256)


def test_tied_compute_params_counts_lm_head_matmul() -> None:
    p = param_breakdown(load_model("llama-3.2-3b"))
    assert p.lm_head == 0
    assert p.compute_params == p.active  # tied: the embedding table doubles as the LM head


def test_load_model_variants(tmp_path: Path) -> None:
    assert load_model("LLAMA-3.1-8B").name == "llama-3.1-8b"
    assert load_model("meta-llama/Llama-3.1-8B-Instruct").name == "llama-3.1-8b"
    model_dir = tmp_path / "my-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(BASE), encoding="utf-8")
    assert load_model(str(model_dir)).name == "my-model"
    assert load_model(str(model_dir / "config.json")).hidden_size == 256
    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(PlannerError, match="not valid JSON"):
        load_model(str(tmp_path / "bad.json"))
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    with pytest.raises(PlannerError, match="JSON object"):
        load_model(str(tmp_path / "list.json"))
    with pytest.raises(PlannerError, match="unknown model"):
        load_model("no-such-model")


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_fetch_hf_config(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        seen.append(request.full_url)
        return _FakeResponse(json.dumps(BASE).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    spec = load_model("hf:org/tiny-model")
    assert spec.name == "org/tiny-model"
    assert seen == ["https://huggingface.co/org/tiny-model/resolve/main/config.json"]


def test_fetch_hf_config_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PlannerError, match="not a valid"):
        models_mod.fetch_hf_config("../etc/passwd")

    def boom(request: Any, timeout: float) -> None:
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(PlannerError, match="gated repos"):
        models_mod.fetch_hf_config("org/model")

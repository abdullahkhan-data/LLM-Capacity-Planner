from __future__ import annotations

import yaml
from fastapi.testclient import TestClient

from capacity_planner import Model, plan
from capacity_planner.server import app

client = TestClient(app)


def test_public_api_aliases() -> None:
    p = plan("llama-3.1-8b", "L40S", quant="fp8", ctx=8192, ttft_ms=500, itl_ms=40)
    assert isinstance(p.deployment.spec, Model)
    assert p.memory.fits
    assert p.slo is not None
    assert p.max_num_seqs <= p.workload_concurrency_cap


def test_health_and_catalogs() -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    assert len(client.get("/v1/models").json()) >= 12
    assert any(g["id"] == "H100-SXM" for g in client.get("/v1/gpus").json())
    assert "/v1/plan" in client.get("/openapi.json").json()["paths"]


def test_plan_endpoint() -> None:
    body = {"model": {"id": "llama-3.1-8b"}, "gpu": "L40S", "quant": "fp8", "ttft_ms": 500, "itl_ms": 40}
    r = client.post("/v1/plan", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["memory"]["fits"]
    assert data["vllm_command"].startswith("vllm serve")
    inline = {
        "model": {
            "hf_config": {
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 100,
            },
            "name": "tiny",
        },
        "gpu": "T4",
    }
    assert client.post("/v1/plan", json=inline).json()["model"]["name"] == "tiny"


def test_plan_endpoint_errors() -> None:
    assert client.post("/v1/plan", json={"model": {"id": "nope"}}).status_code == 422
    assert client.post("/v1/plan", json={"model": {}}).status_code == 422
    assert client.post("/v1/plan", json={"model": {"id": "llama-3.1-8b"}, "tp": 3}).status_code == 422
    assert client.post("/v1/plan", json={"model": {"id": "llama-3.1-8b"}, "tp": 0}).status_code == 422


def test_manifests_endpoint() -> None:
    body = {"model": {"id": "qwen2.5-7b"}, "gpu": "L40S", "quant": "fp8", "platform": "openshift", "namespace": "ai"}
    r = client.post("/v1/manifests", json=body)
    assert r.status_code == 200
    docs = list(yaml.safe_load_all(r.text))
    assert docs[0]["metadata"]["namespace"] == "ai"
    bad = {"model": {"id": "llama-3.3-70b"}, "tp": 2, "mig_profile": "1g.10gb"}
    assert client.post("/v1/manifests", json=bad).status_code == 422


def test_fleet_endpoint() -> None:
    body = {
        "model": {"id": "llama-3.3-70b"},
        "candidates": [
            {"gpu": "H100-SXM", "tp": 2, "quant": "fp8", "usd_per_gpu_hour": 3.0},
            {"gpu": "L40S", "tp": 4, "quant": "fp8", "usd_per_gpu_hour": 1.0},
        ],
        "requests_per_s": 2,
        "prompt_tokens_mean": 1000,
        "output_tokens_mean": 200,
        "ttft_ms": 1500,
        "itl_ms": 60,
        "min_replicas": 2,
    }
    r = client.post("/v1/fleet", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["recommendation"].startswith("Recommended")
    assert all(o["replicas"] >= 2 for o in r.json()["options"] if o["feasible"])
    body["candidates"] = [{"gpu": "V100"}]
    assert client.post("/v1/fleet", json=body).status_code == 422


def test_calibrate_endpoint() -> None:
    body = {
        "model": {"id": "qwen2.5-1.5b"},
        "gpu": "T4",
        "quant": "fp16",
        "measurements": [
            {"concurrency": 1, "prompt_tokens": 512, "output_tokens": 128, "ttft_ms": 60, "itl_ms": 15},
            {"concurrency": 16, "prompt_tokens": 512, "output_tokens": 128, "ttft_ms": 70, "itl_ms": 24},
        ],
    }
    r = client.post("/v1/calibrate", json=body)
    assert r.status_code == 200, r.text
    assert 0 < r.json()["mfu"] <= 1
    body["measurements"] = [{"concurrency": 1, "prompt_tokens": 5, "output_tokens": 5}]
    assert client.post("/v1/calibrate", json=body).status_code == 422

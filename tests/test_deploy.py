from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from capacity_planner import DeployOptions, PlannerError, plan
from capacity_planner.deploy import format_float, resource_name, vllm_command
from capacity_planner.yamlgen import dump, dump_all

SNAPSHOTS = Path(__file__).parent / "snapshots"
UPDATE = os.environ.get("UPDATE_SNAPSHOTS") == "1"


def _check_snapshot(name: str, text: str) -> None:
    path = SNAPSHOTS / name
    if UPDATE or not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    assert text == path.read_text(encoding="utf-8"), f"snapshot {name} changed; rerun with UPDATE_SNAPSHOTS=1"


def _docs(text: str) -> list[dict[str, Any]]:
    docs = [d for d in yaml.safe_load_all(text) if d is not None]
    assert all(isinstance(d, dict) for d in docs)
    return docs


def _assert_deployment_shape(dep: dict[str, Any], gpu_resource: str, gpus: int) -> dict[str, Any]:
    assert dep["apiVersion"] == "apps/v1"
    assert dep["kind"] == "Deployment"
    spec = dep["spec"]
    labels = spec["template"]["metadata"]["labels"]
    assert spec["selector"]["matchLabels"].items() <= labels.items()
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    res = container["resources"]
    assert res["limits"][gpu_resource] == gpus
    assert res["requests"][gpu_resource] == gpus
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["path"] == "/health"
    mounts = {m["name"]: m["mountPath"] for m in container["volumeMounts"]}
    assert mounts["dshm"] == "/dev/shm"  # noqa: S108 - container path
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["dshm"]["emptyDir"]["medium"] == "Memory"
    env = {e["name"]: e for e in container["env"]}
    assert env["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["optional"] is True  # never an inline secret
    assert "value" not in env["HF_TOKEN"]
    assert isinstance(container, dict)
    return container


def test_kubernetes_manifest_snapshot_and_shape() -> None:
    p = plan("llama-3.3-70b", "H100-SXM", tp=4, quant="fp8", kv_dtype="fp8", ctx=16384, ttft_ms=800, itl_ms=40)
    text = p.k8s_yaml(DeployOptions(namespace="llm", replicas=2, model_cache_pvc="hf-cache"))
    _check_snapshot("llama-3.3-70b_h100x4_fp8.k8s.yaml", text)
    deployment, service = _docs(text)
    container = _assert_deployment_shape(deployment, "nvidia.com/gpu", 4)
    pod = deployment["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsUser"] == 1000
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"}
    assert deployment["spec"]["replicas"] == 2
    assert deployment["metadata"]["namespace"] == "llm"
    args = container["args"]
    assert args[0] == "meta-llama/Llama-3.3-70B-Instruct"
    assert args[args.index("--tensor-parallel-size") + 1] == "4"
    assert args[args.index("--max-model-len") + 1] == "16384"
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"
    assert args[args.index("--max-num-seqs") + 1] == str(p.max_num_seqs)
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["model-cache"]["persistentVolumeClaim"]["claimName"] == "hf-cache"
    assert service["kind"] == "Service"
    assert service["spec"]["ports"][0]["targetPort"] == "http"
    assert service["spec"]["selector"] == deployment["spec"]["selector"]["matchLabels"]


def test_openshift_manifest_snapshot() -> None:
    p = plan("qwen2.5-7b", "L40S", quant="fp8", ctx=8192)
    text = p.k8s_yaml(DeployOptions(platform="openshift", namespace="ai"))
    _check_snapshot("qwen2.5-7b_l40s_fp8.openshift.yaml", text)
    deployment, _ = _docs(text)
    pod = deployment["spec"]["template"]["spec"]
    assert "runAsUser" not in pod["securityContext"]  # restricted-v2 SCC assigns the UID
    assert "fsGroup" not in pod["securityContext"]


def test_vllm_command_snapshot() -> None:
    p = plan("gemma-2-9b", "T4", quant="awq", ctx=4096, prompt_tokens=1024, output_tokens=256)
    _check_snapshot("gemma-2-9b_t4_awq.vllm.sh", p.vllm_command())
    args = p.vllm_args()
    assert "--dtype" in args
    assert args[args.index("--dtype") + 1] == "half"
    assert any("pre-quantized AWQ" in n for n in p.notes())


def test_generation_is_deterministic() -> None:
    a = plan("deepseek-v3", "MI300X", tp=8, quant="fp8", ctx=32768).k8s_yaml()
    b = plan("deepseek-v3", "MI300X", tp=8, quant="fp8", ctx=32768).k8s_yaml()
    assert a == b
    deployment, _ = _docs(a)
    _assert_deployment_shape(deployment, "amd.com/gpu", 8)
    assert "nodeSelector" not in deployment["spec"]["template"]["spec"]


def test_mig_manifest() -> None:
    p = plan("llama-3.1-8b", "H100-SXM", quant="fp8", ctx=4096)
    sharing = p.sharing()
    assert sharing
    assert sharing[0].kind == "mig"
    text = p.k8s_yaml(DeployOptions(mig_profile=sharing[0].profile))
    deployment, _ = _docs(text)
    _assert_deployment_shape(deployment, f"nvidia.com/mig-{sharing[0].profile}", 1)
    with pytest.raises(PlannerError):
        plan("llama-3.3-70b", "H100-SXM", tp=2, quant="fp8").k8s_yaml(DeployOptions(mig_profile="3g.40gb"))


def test_time_slicing_note_and_no_sharing_for_tp() -> None:
    assert plan("qwen2.5-1.5b", "L4", ctx=4096).sharing()[0].kind == "time-slicing"
    assert plan("llama-3.3-70b", "H100-SXM", tp=4).sharing() == []


def test_notes_cover_quant_and_platform() -> None:
    assert any("--quantization fp8" in n for n in plan("llama-3.1-8b", "L40S", quant="fp8").notes())
    assert any("MXFP4" in n for n in plan("gpt-oss-20b", "L4", quant="mxfp4", ctx=4096).notes())
    assert any("ROCm" in n for n in plan("llama-3.1-8b", "MI300X").notes())
    assert any("NCCL" in n for n in plan("llama-3.1-8b", "L4", tp=2).notes())


@pytest.mark.parametrize("kwargs", [{"replicas": 0}, {"port": 0}, {"platform": "nomad"}])
def test_deploy_options_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(PlannerError):
        DeployOptions(**kwargs)


def test_helpers() -> None:
    assert resource_name("Qwen/Qwen2.5-7B_Instruct") == "vllm-qwen-qwen2-5-7b-instruct"
    assert len(resource_name("x" * 100)) <= 63
    assert format_float(0.9) == "0.9"
    assert format_float(1.0) == "1"
    assert vllm_command(["m", "--a", "1"]) == "vllm serve m \\\n  --a 1\n"


def test_yaml_emitter_round_trips() -> None:
    doc: dict[str, Any] = {
        "plain": "abc/def-1.2",
        "quoted": "needs: quoting",
        "numeric_string": "8000",
        "reserved": "yes",
        "empty_map": {},
        "empty_list": [],
        "none": None,
        "flag": False,
        "nested": [{"a": 1, "b": [1, 2]}, "x", {"c": {"d": "e"}}],
        "unicode": "مرحبا",
    }
    assert yaml.safe_load(dump(doc)) == doc
    two = dump_all([{"a": 1}, {"b": 2}], header=["hello"])
    assert two.startswith("# hello\n")
    assert list(yaml.safe_load_all(two)) == [{"a": 1}, {"b": 2}]
    with pytest.raises(TypeError):
        dump({"bad": 1.5})  # type: ignore[dict-item]

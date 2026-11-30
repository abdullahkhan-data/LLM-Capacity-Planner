from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from capacity_planner.cli import app

runner = CliRunner()


def _ok(*args: str) -> str:
    result = runner.invoke(app, list(args), env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    return result.output


def _json(*args: str) -> object:
    return json.loads(_ok(*args, "--json"))


def test_version_and_help() -> None:
    assert "capplan" in _ok("--version")
    assert "plan" in _ok("--help")


def test_catalog_commands() -> None:
    assert "deepseek-v3" in _ok("models")
    assert "MI300X" in _ok("gpus")
    models = _json("models")
    assert isinstance(models, list)
    assert {m["name"] for m in models} >= {"llama-3.1-8b", "deepseek-v3"}
    gpus = _json("gpus")
    assert isinstance(gpus, list)
    assert len(gpus) == 12


def test_size_text_and_json() -> None:
    out = _ok(
        "size", "llama-3.1-8b", "--gpu", "L40S", "--tp", "2", "--quant", "fp8", "--ctx", "8192", "--kv-dtype", "fp8"
    )
    assert "FITS" in out
    assert "32,768 B" in out  # KV per token per GPU at tp=2 with fp8
    data = _json("size", "llama-3.1-8b", "--gpu", "L40S", "--tp", "2", "--quant", "fp8", "--kv-dtype", "fp8")
    assert isinstance(data, dict)
    assert data["memory"]["kv_bytes_per_token"] == 32_768
    assert "DOES NOT FIT" in _ok("size", "llama-3.3-70b", "--gpu", "L4")


def test_perf_and_slo() -> None:
    assert "TTFT" in _ok("perf", "qwen2.5-7b", "--gpu", "A10G", "-c", "1,8")
    data = _json("perf", "qwen2.5-7b", "--gpu", "A10G", "-c", "1,8,1000")
    assert isinstance(data, dict)
    assert [p["kv_fits"] for p in data["points"]] == [True, True, False]
    out = _ok(
        "slo",
        "llama-3.3-70b",
        "-g",
        "H100-SXM",
        "-g",
        "L40S",
        "-g",
        "T4",
        "--tp",
        "2",
        "--tp",
        "3",
        "--quant",
        "fp8",
        "--example-prices",
        "--price",
        "H100-SXM=2.5",
    )
    assert "skip" in out
    assert "illustrative" in out
    slo = _json("slo", "llama-3.1-8b", "-g", "L4", "-g", "H100", "--itl-ms", "100", "--price", "L4=0.5")
    assert isinstance(slo, dict)
    assert slo["results"][0]["gpu"] == "L4"
    assert slo["results"][1]["usd_per_million_output_tokens"] is None


def test_plan_command_writes_artifacts(tmp_path: Path) -> None:
    out = _ok(
        "plan",
        "llama-3.1-8b",
        "--gpu",
        "L40S",
        "--quant",
        "fp8",
        "--ttft-ms",
        "500",
        "--itl-ms",
        "40",
        "--platform",
        "openshift",
        "--out-dir",
        str(tmp_path),
    )
    assert "vllm serve meta-llama/Llama-3.1-8B-Instruct" in out
    assert (tmp_path / "vllm-serve.sh").read_text(encoding="utf-8").startswith("#!/usr/bin/env sh")
    docs = list(yaml.safe_load_all((tmp_path / "k8s.yaml").read_text(encoding="utf-8")))
    assert [d["kind"] for d in docs] == ["Deployment", "Service"]
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["schema_version"] == "1"
    assert plan["slo"]["max_concurrency"] > 0
    data = _json("plan", "qwen2.5-1.5b", "--gpu", "L4")
    assert isinstance(data, dict)
    assert data["sharing"][0]["kind"] == "time-slicing"


def test_fleet_command() -> None:
    args = [
        "fleet",
        "llama-3.3-70b",
        "--option",
        "2xH100-SXM:fp8",
        "--option",
        "4xL40S:fp8:fp8",
        "--option",
        "1xT4",
        "--rps",
        "3",
        "--peak-factor",
        "2",
        "--ttft-ms",
        "1500",
        "--itl-ms",
        "60",
    ]
    out = _ok(*args, "--example-prices")
    assert "Recommended" in out
    assert "illustrative" in out
    data = _json(*args, "--price", "H100-SXM=3", "--price", "L40S=1")
    assert isinstance(data, dict)
    assert data["options"][0]["feasible"]
    assert not data["options"][-1]["feasible"]


def test_calibrate_command(root: Path) -> None:
    example = str(root / "examples" / "guidellm_format_example.json")
    out = _ok("calibrate", example, "-m", "qwen2.5-1.5b", "-g", "T4", "-q", "fp16")
    assert "MFU" in out
    data = _json("calibrate", example, "-m", "qwen2.5-1.5b", "-g", "T4", "-q", "fp16")
    assert isinstance(data, dict)
    assert abs(data["mfu"] - 0.42) < 0.03
    single = str(root / "examples" / "aiperf_format_example.json")
    assert "one run" in _ok("calibrate", single, "-m", "qwen2.5-1.5b", "-g", "T4", "-q", "fp16")


@pytest.mark.parametrize(
    "args",
    [
        ["size", "no-such-model"],
        ["size", "llama-3.1-8b", "--tp", "3"],
        ["perf", "llama-3.1-8b", "-c", "a,b"],
        ["perf", "llama-3.1-8b", "-c", "0"],
        ["slo", "llama-3.1-8b", "-g", "L4", "--price", "L4"],
        ["slo", "llama-3.1-8b", "-g", "L4", "--price", "L4=abc"],
        ["plan", "llama-3.1-8b", "--platform", "swarm"],
        ["plan", "llama-3.1-8b", "--ctx", "100"],
        ["fleet", "llama-3.1-8b", "--option", "L4:int3", "--rps", "1"],
        ["calibrate", "missing.json", "-m", "llama-3.1-8b"],
    ],
)
def test_errors_exit_2(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "error" in result.output

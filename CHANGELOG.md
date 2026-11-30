# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - unreleased

### Added

- Hugging Face `config.json` parser covering dense, GQA/MQA, MLA, sliding-window/hybrid and MoE
  architectures, with parameter counts derived from the architecture. Bundled snapshots of 15
  open models.
- GPU catalog of 12 GPUs with dense BF16/FP8 peaks, bandwidth, MIG profiles and Kubernetes labels,
  each with a source URL.
- Weight memory for BF16/FP16/FP8/INT8/AWQ/GPTQ/MXFP4, including group-metadata overhead; KV cache
  per architecture, dtype and tensor-parallel rank; vLLM KV-pool accounting.
- Roofline latency model (prefill/decode, MoE expert coverage, sliding-window attention) and a
  closed-loop concurrency model.
- SLO solver, fleet planner with ranking and availability floor, and cost per 1M tokens from
  user-supplied prices.
- Readers for guidellm and aiperf/genai-perf exports, plus a log-space MFU/MBU fit with residuals.
- `capplan plan`: vLLM arguments plus deterministic Kubernetes/OpenShift manifests and MIG or
  time-slicing hints.
- `capplan` CLI (`models`, `gpus`, `size`, `perf`, `slo`, `plan`, `fleet`, `calibrate`), each with
  `--json` output.
- Optional FastAPI service (`[api]` extra) and Dockerfile.
- Static calculator (Plan, Compare and Fleet tabs; YAML download; shareable URLs) with
  JavaScript/Python parity vectors.
- Golden tests, public-data cross-checks, Hypothesis property tests, manifest snapshot tests, CLI
  and API tests; CI on Python 3.12 and 3.13 with a coverage gate, pip-audit, a container build and
  a Node parity check.

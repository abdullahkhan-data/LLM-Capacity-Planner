# llm-capacity-planner

**Plan LLM serving capacity from first principles, before you buy or reserve GPUs.** Give it a
Hugging Face `config.json`, a GPU and your latency targets. It reports how much memory the weights
and KV cache need under vLLM, how many concurrent users fit within your TTFT/ITL SLOs, what a fleet
costs, and the `vllm serve` command plus Kubernetes/OpenShift manifests to deploy it. You can then
calibrate it with guidellm or aiperf results from your own hardware.

[![CI](https://github.com/abdullahkhan-data/llm-capacity-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullahkhan-data/llm-capacity-planner/actions/workflows/ci.yml)
[![Pages](https://github.com/abdullahkhan-data/llm-capacity-planner/actions/workflows/pages.yml/badge.svg)](https://abdullahkhan-data.github.io/llm-capacity-planner/)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**[Open the calculator](https://abdullahkhan-data.github.io/llm-capacity-planner/)**: it runs in
your browser, nothing is uploaded, and the math is identical to the Python package (checked by
parity tests).

![Calculator: Llama-3.3-70B on 2x H100 with FP8 weights and FP8 KV cache](docs/assets/calculator.png)

## Why

Load generators such as [guidellm](https://github.com/vllm-project/guidellm) and
[aiperf](https://github.com/ai-dynamo/aiperf) measure a server that already exists. VRAM
calculators tell you whether weights fit. Neither answers the planning question: *"for mean TTFT
under 1.5 s and 20 tokens/s per user at 2k-token prompts, which GPU configuration is cheapest,
how many replicas do we need, and what do we deploy?"*

This project covers that gap and complements those tools. It is not a load tester:

- **Architecture-exact memory.** GQA/MQA, DeepSeek MLA (compressed latent + RoPE key, replicated
  across TP ranks), sliding-window and hybrid local/global attention (Gemma 2/3, gpt-oss), MoE
  total vs active parameters, and AWQ/GPTQ group-scale overhead. Parameters are counted from the
  architecture and checked against published figures.
- **vLLM-aware.** It follows the `gpu_memory_utilization` budget, paged KV blocks, the activation
  peak and CUDA-graph allowance, `max_num_seqs`, TP head sharding and replication.
- **Latency you can reason about.** Prefill is modeled as compute-bound and decode as
  memory-bandwidth-bound, with batch effects, MoE expert coverage and interleaved prefills under
  concurrency. Every assumption is named and overridable ([ADR 0002](docs/adr/0002-documented-assumption-defaults.md)).
- **Calibratable.** `capplan calibrate` fits the two efficiency factors to your guidellm/aiperf
  results and reports residuals.
- **Ends in artifacts.** It produces a deterministic `vllm serve` command and Deployment/Service
  YAML with GPU scheduling, probes, `/dev/shm` and a restricted security context, plus MIG and
  time-slicing hints.

## Quickstart

```bash
git clone https://github.com/abdullahkhan-data/llm-capacity-planner && cd llm-capacity-planner
uv sync                                   # Python 3.12+; add --all-extras for the API and dev tools
uv run capplan models                     # bundled model specs
uv run capplan size llama-3.1-8b --gpu L40S --tp 2 --quant fp8 --ctx 8192 --kv-dtype fp8
```

As a library:

```python
from capacity_planner import plan

p = plan(
    "llama-3.3-70b",
    "H100-SXM",
    tp=2,
    quant="fp8",
    kv_dtype="fp8",
    ctx=16384,
    prompt_tokens=2000,
    output_tokens=400,
    ttft_ms=1500,
    itl_ms=50,
)
p.memory.fits, p.slo.max_concurrency  # (True, 81)
print(p.vllm_command())
print(p.k8s_yaml())
```

Any model works: pass a path to a `config.json`, or `hf:org/name` to fetch a public, non-gated
config.

## CLI examples

The outputs below are real output from this code. Latency figures use the default, uncalibrated
efficiency assumptions (MFU 0.5, MBU 0.7).

**Memory plan:** Llama-3.1-8B on 2x L40S with FP8 weights and an FP8 KV cache.

```console
$ capplan size llama-3.1-8b --gpu L40S --tp 2 --quant fp8 --ctx 8192 --kv-dtype fp8
| parameters (total / active)                |    8.03 B / 8.03 B |
| weights @ fp8 (8 bit)                      | 9.08 GB (8.46 GiB) |
| KV cache per token, per GPU (tp=2)         |           32,768 B |
| KV cache per 8,192-token sequence, per GPU |           0.25 GiB |
            Per-GPU memory: L40S x2, KV fp8
| GPU memory                       |        48.00 GiB |
| reserved (1 - 0.9)               |         4.80 GiB |
| weights                          |         4.23 GiB |
| activations (estimate)           |         0.51 GiB |
| CUDA graphs + runtime (assumed)  |         1.00 GiB |
| KV cache pool                    |        37.46 GiB |
| KV cache capacity                | 1,227,424 tokens |
| max concurrent 8,192-token seqs  |              149 |
FITS: up to 149 concurrent 8,192-token sequences per replica
```

**SLO comparison:** Llama-3.3-70B, FP8, 2,000 prompt / 400 output tokens. The prices are example
values passed with `--price`, not quotes.

```console
$ capplan slo llama-3.3-70b -g H100-SXM -g L40S -g A100-80GB --tp 2 --tp 4 --quant fp8 --kv-dtype fp8 \
    --prompt 2000 --output 400 --ttft-ms 1500 --itl-ms 50 \
    --price H100-SXM=3.00 --price L40S=1.00 --price A100-80GB=1.80
| config       | users/replica | limited by | TTFT ms | ITL ms | tok/s/replica | $/GPU-hr | $/1M out |
| 4x H100-SXM  |           196 | itl        |     154 |   49.9 |         3,910 |     3.00 |    0.852 |
| 2x H100-SXM  |            81 | itl        |     238 |   49.9 |         1,612 |     3.00 |    1.034 |
| 4x L40S      |            33 | itl        |     236 |   49.5 |           660 |     1.00 |    1.684 |
| 4x A100-80GB |            32 | itl        |     969 |   49.6 |           631 |     1.80 |    3.168 |
| 2x A100-80GB |            11 | itl        |   1,271 |   48.8 |           215 |     1.80 |    4.643 |
| 2x L40S      |             0 | itl        |       - |      - |             - |     1.00 |        - |
```

`2x L40S` fits the weights, but even one user exceeds a 50 ms ITL: each decode step must stream
about 36 GB per GPU at 864 GB/s.

**Deployment plan:** `capplan plan` writes `plan.json`, `vllm-serve.sh` and `k8s.yaml`.

```console
$ capplan plan qwen2.5-72b --gpu H200 --quant fp8 --ctx 7000 --prompt 1500 --output 350 \
    --ttft-ms 1500 --itl-ms 50 --platform openshift -n llm-serving --replicas 2 --out-dir deploy/
FITS  qwen2.5-72b on 1x H200 (fp8, KV 16-bit), max-model-len 7,000
  KV pool 54.41 GiB/GPU -> 178,288 tokens, 25 full-length sequences
  SLO-safe concurrency per replica: 36 (limited by itl)
  at 36 users: TTFT 305 ms, ITL 49.5 ms, 718 output tok/s

vllm serve Qwen/Qwen2.5-72B-Instruct \
  --served-model-name qwen2.5-72b \
  --tensor-parallel-size 1 \
  --max-model-len 7000 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 36 \
  --max-num-batched-tokens 8192 \
  --quantization fp8 \
  --port 8000
```

**Fleet planning:** rank configurations for a traffic profile (`--rps`, `--peak-factor`, token
means and maxima, `--min-replicas` for N+1). See the
[case study](docs/case-study-70b-on-prem.md): an Arabic-capable 70B-class model for 400 internal
users on-prem, built on generic assumptions.

**Calibration:** fit MFU/MBU to measured results.

```console
$ capplan calibrate examples/guidellm_format_example.json -m qwen2.5-1.5b -g T4 -q fp16
Fitted on 5 run(s): MFU = 0.419, MBU = 0.635  (RMSE of log error 0.029, mean |error| 2.6%)
```

That example file is **synthetic**. The planner generated it (MFU 0.42, MBU 0.63, +/-4% noise) to
demonstrate the guidellm format and to test that the fit recovers known values. It is not a
measurement.

Every command accepts `--json` for CI and IaC pipelines. `capplan --help` lists all options.

## HTTP API and container

```bash
uv sync --extra api && uv run uvicorn capacity_planner.server:app --port 8080   # OpenAPI at /docs
docker build -t llm-capacity-planner . && docker run -p 8080:8080 llm-capacity-planner
```

Endpoints: `POST /v1/plan`, `/v1/manifests` (YAML), `/v1/fleet`, `/v1/calibrate`; `GET /v1/models`,
`/v1/gpus`, `/healthz`. The service is stateless and makes no outbound calls.

## How it works

```mermaid
flowchart LR
    A["config.json"] --> B["Model spec<br/>params, KV shape"]
    G["GPU datasheet<br/>memory, BW, TFLOPS"] --> C
    B --> C["Memory<br/>weights + KV + vLLM budget"]
    C --> D["Roofline latency<br/>prefill: FLOPs / (peak x MFU)<br/>decode: bytes / (BW x MBU)"]
    M["guidellm / aiperf results"] -.-> F["Calibrate<br/>fit MFU, MBU"] -.-> D
    D --> E["SLO solver<br/>max users per replica"]
    E --> H["Fleet + cost<br/>replicas, $/1M tokens"]
    E --> I["Deploy<br/>vllm serve + K8s YAML"]
```

Key formulas (the full derivations, assumption register and references are in
**[docs/methodology.md](docs/methodology.md)**):

| Quantity | Formula |
|---|---|
| Weights | `quantized_params x (bits + (scale+zero bits)/group) / 8 + other_params x 2` |
| KV per token (GQA) | `2 x kv_heads/tp x head_dim x layers x dtype_bytes` |
| KV per token (MLA) | `(kv_lora_rank + qk_rope_head_dim) x layers x dtype_bytes` (every TP rank) |
| KV pool | `util x GPU memory - weights/tp - activation peak - CUDA graphs - non-torch` |
| Prefill | `max((2 N_active P + attention) / (peak x MFU), bytes / (BW x MBU))` |
| Decode step | `max(FLOPs / (peak x MFU), (weights read + batch x KV) / (BW x MBU))` |
| Under load | `T = c t_prefill + O t_decode(c)`, `ITL = t_decode + (c-1) t_prefill / O` |
| Fleet | `replicas = max(ceil(peak rps / (c* / T)), min_replicas)` |

More: [architecture](docs/architecture.md) · [design decisions](docs/adr/README.md) ·
[validation](docs/validation.md).

## Validation

- **Golden tests** use values derived by hand from published configs. Llama-3.1-8B BF16 KV =
  32 x 8 x 128 x 2 x 2 = **131,072 B/token**. DeepSeek-V3 MLA = 61 x (512 + 64) x 2 =
  **70,272 B/token**. Llama-3.3-70B AWQ int4 weights = **39,767,785,472 B**. Exact parameter
  counts are tested for Llama, Mixtral and DeepSeek-V3.
- **Public cross-checks** cite their sources. The planner matches the Hugging Face Llama 3.1
  blog's KV-cache table to within 0.006 GiB at 1k/16k/128k tokens. It also matches the DeepSeek-V2
  MLA cache formula, the DeepSeek-V3, Mixtral, Qwen3-MoE and gpt-oss total/active parameter
  claims, and HF model-page parameter counts.
- **Property tests** (Hypothesis) cover monotonicity in context, batch and concurrency, TP
  sharding conservation, and calibration recovery.
- **Manifests** are parsed and shape-checked, and pinned by snapshots.
- **JS/Python parity**: 626 checks across 21 plans, 3 manifests, 3 config parses and 2 fleets.
- **Quality gates**: 139 tests, about 98% coverage (gate: 90%), mypy `--strict`, ruff
  including security rules, and pip-audit in CI.

Details: [docs/validation.md](docs/validation.md).

## Limitations

- **The latency model is not yet calibrated against real measurements.** No measured benchmark
  results ship with this repository. Until they do, treat TTFT/ITL/throughput as roofline estimates
  under stated efficiency assumptions, and run a load test before committing hardware. The
  [calibration notebook](benchmarks/) collects that data on a free T4.
- It predicts means, not p95/p99 tails, and length distributions are reduced to means and a max.
- It does not model speculative decoding, prefix-cache hits, disaggregated prefill/decode,
  pipeline or expert parallelism, LoRA, CPU offload or multi-node networking. Tensor-parallel
  communication is folded into MFU/MBU.
- GPU figures are datasheet peaks. A10G figures are approximate because NVIDIA publishes no A10G
  datasheet.

## Roadmap

- [ ] Calibrate on a Kaggle/Colab T4 with vLLM + guidellm, and publish fitted MFU/MBU and residuals
- [ ] Validate the KV-pool estimate against vLLM's logged "GPU KV cache size" on several GPUs
- [ ] Speculative decoding (draft/accept-rate aware ITL)
- [ ] Prefix caching (shared system prompts and RAG templates) in TTFT and KV accounting
- [ ] Latency percentiles from request-length distributions
- [ ] Pipeline, expert and data-parallel attention for large MoE/MLA models
- [ ] `kubectl apply --dry-run=server` validation of generated manifests in CI; Helm chart output
- [ ] SGLang and TensorRT-LLM memory accounting profiles

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Math changes need a derivation, a golden test and the JS
port. Report vulnerabilities privately per [SECURITY.md](SECURITY.md).

## Citation

If this project helps your work, please cite it ([CITATION.cff](CITATION.cff)):

```bibtex
@software{khan_llm_capacity_planner,
  author  = {Khan, Abdullah},
  title   = {llm-capacity-planner: first-principles, calibratable capacity planning for LLM serving},
  url     = {https://github.com/abdullahkhan-data/llm-capacity-planner},
  version = {0.1.0},
  license = {Apache-2.0}
}
```

## License

[Apache-2.0](LICENSE)

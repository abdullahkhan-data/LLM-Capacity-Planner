# Validation

This page separates what has been checked from what has not. Status as of v0.1.0.

## Memory and parameter math: validated

### Golden tests (`tests/test_golden.py`)

Each expected value is derived by hand in a comment from the published `config.json`.

| Quantity | Expected | Derivation |
|---|---|---|
| Llama-3.1-8B KV, BF16 | 131,072 B/token | 32 layers x 8 KV heads x 128 x 2 (K,V) x 2 B |
| Llama-3.1-8B KV, TP=2 / TP=8 / TP=16 | 65,536 / 16,384 / 16,384 B per GPU | heads split; replicated when tp > 8 |
| Llama-3.3-70B KV, BF16 | 327,680 B/token | 80 x 8 x 128 x 2 x 2 |
| DeepSeek-V3 MLA KV, BF16 / FP8 | 70,272 / 35,136 B/token | 61 x (512 + 64) x 2 or 1 B, same on every TP rank |
| Gemma-2-9B KV at 8,192 tokens | 2,116,681,728 B | 21 global x 512 blocks + 21 local x 257 blocks, x 16 x 8,192 B |
| Llama-3.1-8B parameters | 8,030,261,248 | layer-by-layer sum |
| Llama-3.3-70B parameters | 70,553,706,496 | layer-by-layer sum |
| Mixtral-8x7B total / active | 46,702,792,704 / 12,879,925,248 | 8 experts, 2 active |
| DeepSeek-V3 total / active | 671,026,404,352 / 37,552,282,624 | MLA + 3 dense + 58 MoE layers (MTP excluded) |
| Llama-3.3-70B AWQ int4 weights | 39,767,785,472 B | 4.15625 bits on linear layers + 16-bit embeddings |

### Public cross-checks (`tests/test_public_validation.py`)

| Source | Claim | Ours | Tolerance |
|---|---|---|---|
| HF blog "Llama 3.1", KV cache table (https://huggingface.co/blog/llama31) | 8B: 0.125 / 1.95 / 15.62 GB at 1k / 16k / 128k tokens; 70B: 0.313 / 4.88 / 39.06 GB | identical (the blog's "GB" are GiB) | +/- 0.006 |
| Same blog, weights table | 8B: 16 GB FP16, 8 GB FP8; 70B: 140 GB / 70 GB | 16.06 / 8.03 / 141.1 / 70.6 GB | 3% |
| DeepSeek-V2 paper, Table 1 (arXiv:2405.04434) | MLA caches (d_c + d_h^R) l = 4.5 d_h l elements | 576 x 61 | exact |
| DeepSeek-V3 report (arXiv:2412.19437) | 671B total, 37B activated | 671.0B, 37.6B | 0.5%, 2% |
| Mixtral paper (arXiv:2401.04088) | 47B total, 13B active | 46.7B, 12.9B | 1% |
| Qwen3-30B-A3B model card | 30.5B total, 3.3B activated | 30.53B, 3.35B | 0.05B / 0.06B |
| gpt-oss-20b model card | 21B total, 3.6B active, runs within 16 GB with MXFP4 | 20.9B, 3.61B, 13.75 GB | 1% |
| HF model pages ("Model size") | 8.03B, 70.6B, 7.62B, 72.7B, 14.7B, 9.24B | matches | 0.6% |

### Property tests (`tests/test_memory.py`, `tests/test_perf.py`, Hypothesis)

- KV per sequence is monotone in context; paged allocation is never below the exact cache.
- Max concurrent sequences never increase with context; the KV pool does not depend on context.
- KV in use is monotone in batch; weight bytes are monotone in bits per weight.
- TP conservation: sharded KV summed over ranks equals the unsharded cache (or a replicated
  multiple for MLA and `tp > kv_heads`); per-GPU weights x TP equals the total.
- TTFT, ITL and throughput are monotone in concurrency; higher MFU/MBU is never slower.
- Calibration recovers the MFU/MBU that generated synthetic data whenever they are identifiable.

## Latency model: not yet validated against measurements

No measured benchmark results ship with this repository, and none are claimed. The latency
predictions are a roofline model with assumed efficiencies (MFU 0.5, MBU 0.7). I have not found
public benchmark reports that state every condition needed for a like-for-like comparison
(engine version, flags, request shape, concurrency, GPU clocks), so there is no comparison table
here.

`examples/*_format_example.*` are **synthetic** files in the guidellm / aiperf / genai-perf export
formats. The planner generated them itself (MFU 0.42, MBU 0.63, +/-4% wobble) so the readers and
the fit can be tested. They are not measurements.

### How calibration data will be collected

`benchmarks/kaggle_t4_vllm_guidellm.ipynb` runs vLLM with Qwen2.5-1.5B-Instruct on a free Kaggle
or Colab T4, sweeps concurrency with guidellm, and runs `capplan calibrate` on the result. When
real runs are added they will go in `benchmarks/results/` with the hardware, versions and flags,
and this page will report the fitted MFU/MBU and the residuals as measured. Community submissions
use the "Benchmark submission" issue template.

## Deployment artifacts: validated for shape, not applied to a cluster in CI

- Generated YAML is parsed with PyYAML and checked for structure: selector/label consistency, GPU
  requests equal limits, probes, security context, `/dev/shm`, and no inline secrets.
- Snapshot tests pin the exact text for a Kubernetes, an OpenShift and a vLLM-command case.
- The same text is reproduced byte-for-byte by the JavaScript port (parity vectors).
- Not done in CI: `kubectl apply --dry-run=server` against a live API server, or booting vLLM with
  the generated flags. Both are on the roadmap.

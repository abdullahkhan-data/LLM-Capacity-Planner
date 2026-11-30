# Methodology

This document defines every number `capplan` and the calculator produce. Symbols follow the
Hugging Face `config.json` field names. All byte counts are per GPU of one tensor-parallel (TP)
group unless stated otherwise. Code references point at `src/capacity_planner/`.

Contents: [1 Architecture](#1-architecture-and-parameter-count) ·
[2 Weights](#2-weight-memory) · [3 KV cache](#3-kv-cache) · [4 vLLM memory](#4-vllm-memory-accounting) ·
[5 Latency](#5-latency-roofline) · [6 Concurrency](#6-concurrency-model) · [7 SLO solver](#7-slo-solver) ·
[8 Fleet](#8-fleet-sizing) · [9 Cost](#9-cost) · [10 Calibration](#10-calibration) ·
[11 Deployment artifacts](#11-deployment-artifacts) · [12 Assumptions](#12-assumption-register) ·
[13 Limitations](#13-limitations) · [References](#references)

## 1. Architecture and parameter count

`models.spec_from_hf_config` reads the fields below. Multimodal configs with a `text_config`
block are reduced to the text decoder (vision towers are not counted).

| Concept | Fields | Notes |
|---|---|---|
| Core | `hidden_size` (h), `num_hidden_layers` (L), `num_attention_heads` (H), `num_key_value_heads` (K, default H), `head_dim` (d, default h/H), `vocab_size` (V) | `head_dim` can differ from h/H (Mistral-Small: 128 vs 160). |
| MLA | `kv_lora_rank` (r_kv), `q_lora_rank` (r_q), `qk_rope_head_dim` (d_R), `qk_nope_head_dim`, `v_head_dim` | Present means multi-head latent attention [DeepSeek-V2]. |
| Sliding window | `sliding_window` (w), `layer_types`, `sliding_window_pattern`, `use_sliding_window`, `max_window_layers` | Gemma 2 alternates (even layers local); Gemma 3 uses 5 local : 1 global; gpt-oss lists `layer_types`; Qwen2 ships `sliding_window` but disables it. |
| MoE | `n_routed_experts` / `num_local_experts` / `num_experts` (E), `num_experts_per_tok` (k), `moe_intermediate_size` (f_e), `n_shared_experts`, `shared_expert_intermediate_size`, `first_k_dense_replace`, `moe_layer_freq`, `decoder_sparse_step`, `mlp_only_layers` | Which layers are MoE follows each family's HF implementation. |
| Embeddings | `tie_word_embeddings` | Missing means `False`, except Gemma (HF default `True`). |

Parameters are **counted from the architecture**, not copied from model cards, so the counts double
as a parser self-check (see [validation](validation.md)). Per layer:

- Attention (standard): `h*H*d + 2*h*K*d + H*d*h` (+ q/k/v bias for Qwen2, + o bias if `attention_bias`, + q/k RMSNorm for Qwen3/Gemma 3).
- Attention (MLA): `h*r_q + r_q*H*(d_nope+d_R) + h*(r_kv+d_R) + r_kv*H*(d_nope+d_v) + H*d_v*h` (+ latent norms).
- Gated MLP (SwiGLU/GeGLU): `3*h*intermediate_size`.
- MoE layer: `E*3*h*f_e` routed + shared experts + router `E*h`.
- Norms: 2 per layer (4 for Gemma 2/3) plus the final norm.

Total adds the embedding `V*h` and, when untied, an LM head `V*h`. **Active** parameters replace
the routed experts by `k` of them. **Compute parameters** (used for FLOPs) are the active parameters
minus the embedding lookup, plus one `h*V` LM-head matmul.

## 2. Weight memory

```
bytes = Q * b_eff / 8 + (P_total - Q) * 2
b_eff = bits + (scale_bits + zero_bits) / group_size
```

`Q` is the number of quantized parameters: every linear layer inside the decoder blocks for
`scope = linear`, only MoE experts for `scope = experts`. Embedding, LM head, router, norms and
biases stay 16-bit, which is how AWQ, GPTQ and FP8 checkpoints for vLLM are produced.

| Scheme | bits | group | scale + zero bits | b_eff | Compute path modeled |
|---|---|---|---|---|---|
| bf16 / fp16 | 16 | - | - | 16 | BF16 tensor cores |
| fp8 | 8 | per-tensor/channel | ignored | 8 | FP8 tensor cores (W8A8) if the GPU has them, else BF16 (W8A16) |
| int8 | 8 | per-channel | ignored | 8 | BF16 (weight-only W8A16) |
| awq / gptq | 4 | 128 | 16 + 4 | 4.15625 | BF16 (W4A16) [AWQ, GPTQ] |
| mxfp4 | 4 | 32 | 8 + 0 | 4.25 | experts only, BF16 compute [OCP MX] |

Worked example (golden test): Llama-3.3-70B in AWQ int4 stores 68,451,041,280 linear weights at
4.15625 bits (35,562,455,040 B) plus 2,102,665,216 16-bit parameters (4,205,330,432 B) =
**39,767,785,472 B**. With TP, each rank holds `bytes / tp` (vocab-parallel embeddings; replicated
norms are negligible).

## 3. KV cache

Per token, per layer, per GPU:

```
standard / GQA / MQA :  2 * K_rank * d * dtype_bytes,   K_rank = K / tp  (or 1 if tp > K)
MLA                  :  (r_kv + d_R) * dtype_bytes      (not sharded: every TP rank stores it)
```

`K_rank` reflects vLLM's behaviour: KV heads are split across TP ranks and replicated when
`tp > K`. For MLA, vLLM stores the compressed latent plus the decoupled RoPE key [DeepSeek-V2,
eq. 9-10]; the cache is replicated on every rank under TP, which is why large MLA deployments use
data-parallel attention.

Golden values: Llama-3.1-8B BF16 = 32 x 8 x 128 x 2 x 2 = **131,072 B/token**; DeepSeek-V3 BF16 =
61 x (512 + 64) x 2 = **70,272 B/token** (35,136 with an FP8 cache).

**Sliding window.** A sliding layer keeps at most `w` tokens. Exact bytes for a sequence of `n`
tokens: `per_layer * (L_full * n + L_sliding * min(n, w))`.

**Paged allocation.** vLLM allocates fixed blocks of `block_size` tokens [PagedAttention]. A
sequence of `n` tokens reserves `ceil(n / B)` blocks per full-attention layer and at most
`ceil(w / B) + 1` per sliding layer (the window can straddle a block boundary):

```
kv_per_sequence(n) = per_layer * B * (L_full * ceil(n/B) + L_sliding * min(ceil(n/B), ceil(w/B) + 1))
```

## 4. vLLM memory accounting

vLLM sizes its KV pool at start-up by profiling a forward pass [vLLM engine args]:

```
KV_pool = gpu_memory_utilization * M_gpu - W/tp - A_peak - G_cudagraph - N_nontorch
KV cache tokens      = floor(KV_pool / (B * kv_bytes_per_token)) * B        (vLLM's "GPU KV cache size")
max concurrent seqs  = floor(KV_pool / kv_per_sequence(ctx))
```

- `M_gpu` is the catalog capacity treated as GiB. Usable memory reported by `nvidia-smi` is a few
  percent lower on some parts; lower `gpu_memory_utilization` if you are close to the edge.
- `A_peak` (activation peak) is **estimated**. vLLM measures it with a dummy batch of
  `max_num_batched_tokens` tokens; we approximate the largest live tensors per token in BF16:
  residual + normed hidden (`2h`), the QKV output, and the gated-MLP intermediate (`2 * ffn`,
  `ffn = max(dense intermediate, k*f_e + shared)`), sharded by TP, plus FP32 logits for
  `max_num_seqs` sampled rows:
  `A_peak = T * 2 * (2h + (attn_width + 2*ffn)/tp) + max_num_seqs * V * 4`.
- `G_cudagraph` and `N_nontorch` are fixed allowances (0.5 GiB each by default). They vary with
  vLLM version, batch-size capture list, NCCL and driver; read your startup log and override them.

The model **fits** when the pool holds at least one sequence of `ctx` (vLLM refuses to start
otherwise). Note that `max concurrent seqs` assumes every sequence reaches `ctx`; vLLM allocates
blocks on demand, so a workload of shorter requests runs more sequences. The SLO solver therefore
sizes KV for the planned `prompt + output` length, and `--max-num-seqs` is set from that.

## 5. Latency (roofline)

Each phase takes the maximum of its compute time and its memory time [Roofline]:

```
t = max( FLOPs / (tp * peak_FLOPs * MFU),  bytes_read_per_rank / (BW * MBU) )
```

`peak_FLOPs` is the **dense** datasheet tensor-core peak (2:4 sparsity numbers are halved): the FP8
peak when the scheme computes in FP8 on a GPU with FP8 tensor cores, otherwise BF16/FP16. MFU and
MBU are the achieved fractions of peak compute and bandwidth [PaLM; Databricks].

**Prefill** of a `P`-token prompt (one sequence):

```
FLOPs = 2 * N_compute * P + 2 * H * (d_qk + d_v) * pairs(P)
pairs(P) = L_full * P(P+1)/2 + L_sliding * (w(w+1)/2 + (P - w) * w   if P > w)
bytes = weights read (all experts touched by P tokens) + P tokens of KV written
```

`2N` FLOPs per token for the matmuls follows [Kaplan et al.]; the attention term counts QK^T and
attention x V over causal (query, key) pairs. For MLA we use the non-absorbed shapes
(`d_qk = d_nope + d_R`, `d_v = v_head_dim`).

**Decode** step for a batch of `b` sequences with average context `c`:

```
FLOPs = b * (2 * N_compute + 2 * H * (d_qk + d_v) * (L_full*c + L_sliding*min(c, w)))
bytes = W_read(b) + b * KV_exact(c)
W_read(b) = W - W_embedding(if untied) - W_experts + W_experts * (1 - (1 - k/E)^b)
```

At small batch decode streams the weights once per step and is memory-bound [Pope et al.]; as the
batch grows the KV reads and FLOPs grow until the step turns compute-bound. For MoE, the expected
fraction of experts touched by `b` tokens under uniform routing is `1 - (1 - k/E)^b`, so small
batches read far fewer weights than the model's total size.

## 6. Concurrency model

`perf.perf_point` models `c` closed-loop users. Each sends a `P`-token prompt and receives `O`
tokens, then immediately sends the next request. Under continuous batching all decodes share one
step, and each prefill stalls that step once (chunked prefill [Sarathi-Serve] spreads the stall but
does not remove the work):

```
round     T = c * t_prefill + O * t_decode(c, P + O/2)
TTFT        = t_prefill + rho * t_prefill / (2 * (1 - rho)),     rho = (c - 1) * t_prefill / T
ITL         = t_decode + (c - 1) * t_prefill / O
throughput  = c * O / T tokens/s,    request rate = c / T,    per-user speed = 1 / ITL
```

The TTFT wait is an M/D/1-style approximation of queueing behind the other users' prefills. With
one user there is no wait and ITL equals the decode step. These are **mean** values; p95/p99 tails
depend on arrival burstiness and length distributions that a mean model does not capture.

## 7. SLO solver

`slo.solve_slo` increases `c` from 1 and stops at the first violation of mean TTFT or ITL, or when
`c` exceeds the KV capacity for `P + O`-token sequences or `max_num_seqs`. The result reports the
binding constraint (`ttft`, `itl`, `kv_memory`, `max_num_seqs`, or `fit` when nothing fits). TTFT
and ITL are non-decreasing in `c` (property-tested), so the scan finds the largest feasible `c`.

## 8. Fleet sizing

For a traffic profile with average rate `lambda`, peak factor `phi`, and mean lengths `P`, `O`:

```
replica rate  mu = c* / T(c*)                      (Little's law at the SLO-safe concurrency c*)
replicas      R  = max(ceil(phi * lambda / mu), min_replicas)
GPUs          = R * tp
peak utilisation = phi * lambda / (R * mu)
```

`max-model-len` is sized from the longest prompt plus output (default: twice the means). Candidates
that do not fit that length, or miss the SLO even with one user, are reported with the reason.
Ranking: by $/hour when every feasible option has a price, otherwise by GPU count.

## 9. Cost

```
$ per 1M output tokens = price_per_GPU_hour * GPUs / (output_tokens_per_s * 3600) * 1e6
```

For a single replica the throughput is the replica's at the operating point. For a fleet it is the
**average** traffic actually served (`lambda * O`), because capacity provisioned for the peak sits
partly idle the rest of the time. Prices are always user inputs. The catalog's
`example_usd_per_hour` values are illustrative placeholders shown with an "example" label.

## 10. Calibration

`calibrate.load_measurements` reads:

- guidellm `benchmarks.json`: `benchmarks[*].metrics.{time_to_first_token_ms, inter_token_latency_ms,
  prompt_token_count, output_token_count}.successful.{mean, median, percentiles.pNN}` and the
  strategy (`config.strategy`, or `args.strategy` in older reports; `type_` synchronous/concurrent,
  `streams`), falling back to the measured `request_concurrency` mean.
- aiperf `profile_export_aiperf.json`: top-level `time_to_first_token`, `inter_token_latency`,
  `input_sequence_length`, `output_sequence_length` blocks with `avg`/`pNN`; concurrency from
  `input_config` or `run_info.variation_values`, or `--concurrency`.
- aiperf / genai-perf CSV: `Metric,avg,...` rows by display name; concurrency via `--concurrency`.

`calibrate.fit_efficiency` minimises

```
loss(MFU, MBU) = sum_i [ ln(TTFT_pred_i / TTFT_meas_i)^2 + ln(ITL_pred_i / ITL_meas_i)^2 ]
```

over `[0.01, 1]^2` with a log-spaced grid followed by a pattern search (deterministic, no SciPy).
Log errors weight a 10% miss equally at 20 ms and 2 s. The report lists per-run residuals, RMSE of
log error and mean absolute percentage error. A parameter is identifiable only if some measured
phase is bound by it: if every prefill is memory-bound, MFU is unconstrained. Fitting two
parameters to a single run is exact and proves nothing, so the CLI warns.

## 11. Deployment artifacts

`deploy.py` turns a plan into:

- `vllm serve` arguments: `--tensor-parallel-size`, `--max-model-len`, `--gpu-memory-utilization`,
  `--max-num-seqs` (SLO-safe concurrency when targets are set), `--max-num-batched-tokens`,
  `--kv-cache-dtype fp8`, `--quantization fp8`, and `--dtype half` on GPUs without BF16.
- A Kubernetes `Deployment` and `Service`: GPU requests/limits (`nvidia.com/gpu`, `amd.com/gpu`, or
  a MIG resource), a GPU Feature Discovery node selector and toleration, a memory-backed `/dev/shm`
  for NCCL, startup/readiness/liveness probes on `/health`, a restricted security context (no
  privilege escalation, all capabilities dropped, `RuntimeDefault` seccomp; fixed UID on Kubernetes,
  SCC-assigned UID on OpenShift), `HF_TOKEN` from an optional Secret (never inlined), usage
  telemetry disabled, and `maxSurge: 0` rolling updates so upgrades do not need spare GPUs.
- Host memory request: `ceil(weights / GiB) + 8` GiB (weights are staged through page cache while loading).
- Sharing hints: the smallest MIG profile (from the NVIDIA MIG user guide) whose proportional slice
  still fits the model, or a two-way time-slicing note on GPUs without MIG when one sequence needs
  under half the memory.

The YAML emitter is a small deterministic subset implemented identically in Python and JavaScript
so manifests are byte-identical in the CLI, the API and the calculator (checked by parity vectors).

## 12. Assumption register

| Assumption | Default | Where | How to replace it |
|---|---|---|---|
| Prefill MFU | 0.50 | `perf.DEFAULT_MFU` | `capplan calibrate` on your results, then `--mfu` |
| Decode MBU | 0.70 | `perf.DEFAULT_MBU` | same, `--mbu` |
| `gpu_memory_utilization` | 0.90 | `VllmAssumptions` | vLLM default; `--gpu-memory-utilization` |
| `block_size` | 16 | `VllmAssumptions` | vLLM default |
| `max_num_seqs` | 256 | `VllmAssumptions` | varies by vLLM version and GPU; `--max-num-seqs` |
| `max_num_batched_tokens` | 8192 | `VllmAssumptions` | varies by vLLM version and GPU |
| CUDA graph memory | 0.5 GiB | `VllmAssumptions` | read from the vLLM startup log |
| Non-torch memory | 0.5 GiB | `VllmAssumptions` | read from the vLLM startup log |
| GPU memory | vendor GB treated as GiB | `data/gpus.json` | edit the catalog for your SKU |
| MoE routing | uniform | `memory.expert_fraction` | real routing is skewed; calibrate MBU |
| TP communication | folded into MFU/MBU | - | calibrate per TP size |

## 13. Limitations

- Mean-value model: no latency percentiles, no length distributions beyond means and a max.
- Not modeled: speculative decoding, prefix caching hits, disaggregated prefill/decode, pipeline
  and expert parallelism, LoRA adapters, CPU offload, multi-node interconnect.
- MLA decode uses non-absorbed FLOP shapes; FlashMLA-style absorbed kernels change the compute term.
- Datasheet peaks are upper bounds; clocks, power caps and thermals lower them, which MFU/MBU absorb.
- No measured calibration ships yet; see [validation](validation.md) and `benchmarks/`.

## References

- [PagedAttention] Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023. https://arxiv.org/abs/2309.06180
- [vLLM engine args] vLLM documentation, engine arguments (`gpu_memory_utilization`, `block_size`, `max_num_seqs`, `max_num_batched_tokens`, `kv_cache_dtype`). https://docs.vllm.ai/en/latest/configuration/engine_args.html
- [DeepSeek-V2] DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", 2024, section 2.1 (MLA) and Table 1. https://arxiv.org/abs/2405.04434
- [DeepSeek-V3] DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024. https://arxiv.org/abs/2412.19437
- [GQA] Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023. https://arxiv.org/abs/2305.13245
- [Mistral 7B] Jiang et al., 2023 (sliding-window attention). https://arxiv.org/abs/2310.06825
- [Gemma 2] Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size", 2024 (local/global attention). https://arxiv.org/abs/2408.00118
- [Mixtral] Jiang et al., "Mixtral of Experts", 2024. https://arxiv.org/abs/2401.04088
- [AWQ] Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", 2023. https://arxiv.org/abs/2306.00978
- [GPTQ] Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", 2022. https://arxiv.org/abs/2210.17323
- [OCP MX] Open Compute Project, "OCP Microscaling Formats (MX) v1.0 Specification", 2023. https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
- [Roofline] Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 2009. https://doi.org/10.1145/1498765.1498785
- [Kaplan et al.] "Scaling Laws for Neural Language Models", 2020 (2N FLOPs per token). https://arxiv.org/abs/2001.08361
- [PaLM] Chowdhery et al., 2022, appendix B (model FLOPs utilization). https://arxiv.org/abs/2204.02311
- [Pope et al.] "Efficiently Scaling Transformer Inference", 2022. https://arxiv.org/abs/2211.05102
- [Databricks] "LLM Inference Performance Engineering: Best Practices", 2023 (MBU). https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices
- [Sarathi-Serve] Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024. https://arxiv.org/abs/2403.02310
- [Little] Little, "A Proof for the Queuing Formula: L = lambda W", Operations Research 1961.
- [MIG] NVIDIA Multi-Instance GPU user guide, supported profiles. https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html
- GPU datasheets: see `source_url` per GPU in `src/capacity_planner/data/gpus.json`.

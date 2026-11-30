# Case study: a self-hosted, Arabic-capable 70B-class model for 400 internal users

This is a worked example of the planning process with `capplan`. The organisation, traffic and
prices are **generic assumptions** chosen for illustration. They describe no real deployment and
no measured system. Every number below is printed by the commands shown, so you can reproduce it
and change the assumptions.

## 1. Requirements

| Requirement | Assumption | Reasoning |
|---|---|---|
| Model | Qwen2.5-72B-Instruct | Open weights, 70B class, and its model card lists Arabic among the 29+ supported languages. |
| Users | 400 named internal users | Assistant and RAG question answering. |
| Peak load | 25% of users active, one request per minute each: 100 req/min = **1.68 req/s** | Office-hours peak. |
| Average load | half of peak: **0.84 req/s**, so peak factor 2 | Typical working-day shape. |
| Request shape | mean 1,500 prompt tokens (question + retrieved passages), 350 output tokens | RAG prompts are long; answers are paragraphs. |
| Longest request | 6,000 prompt + 1,000 output tokens, so `--max-model-len 7000` | Upper bound for the retriever's context budget. |
| Latency SLO | mean TTFT <= 1.5 s, mean ITL <= 50 ms (about 20 tokens/s, faster than reading speed) | Interactive chat. |
| Availability | at least 2 replicas (N+1) | One node can be drained for maintenance. |
| Data residency | on-prem, no external API calls | The manifests disable vLLM usage telemetry. |

## 2. Does one replica fit?

```console
$ capplan size qwen2.5-72b --gpu H100-SXM --tp 2 --quant fp8 --ctx 7000
...
| weights                         |      35.02 GiB |
| activations (estimate)          |       0.92 GiB |
| CUDA graphs + runtime (assumed) |       1.00 GiB |
| KV cache pool                   |      35.06 GiB |
| KV cache capacity               | 229,744 tokens |
| max concurrent 7,000-token seqs |             32 |
FITS: up to 32 concurrent 7,000-token sequences per replica
```

72.7B parameters in FP8 are 75.2 GB of weights (embedding and LM head stay BF16). Split over two
H100s, about half of each GPU's 72 GiB budget is left for KV cache. Qwen2.5-72B uses GQA with 8 KV
heads, so the cache costs 327,680 B per token across the pair (163,840 B per GPU).

## 3. Compare candidate fleets

```console
$ capplan fleet qwen2.5-72b \
    --option 2xH100-SXM:fp8 --option 1xH200:fp8 --option 4xL40S:fp8:fp8 \
    --option 2xA100-80GB:awq --option 8xL4:awq --option 4xA100-80GB:bf16 \
    --rps 0.84 --peak-factor 2 --prompt 1500 --output 350 --prompt-max 6000 --output-max 1000 \
    --ttft-ms 1500 --itl-ms 50 --min-replicas 2 --example-prices
```

| # | config | users/replica | limited by | replicas | GPUs | peak util | $/hour (example) | $/1M out (example) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1x H200 fp8 | 36 | itl | 2 | 2 | 41% | 7.00 | 6.614 |
| 2 | 2x A100-80GB awq | 17 | itl | 2 | 4 | 88% | 7.20 | 6.803 |
| 3 | 4x L40S fp8, kv fp8 | 37 | itl | 2 | 8 | 40% | 8.00 | 7.559 |
| 4 | 8x L4 awq | 17 | itl | 2 | 16 | 87% | 8.00 | 7.559 |
| 5 | 2x H100-SXM fp8 | 80 | itl | 2 | 4 | 18% | 12.00 | 11.338 |
| 6 | 4x A100-80GB bf16 | 23 | itl | 2 | 8 | 64% | 14.40 | 13.605 |

Prices are the catalog's illustrative placeholders, not quotes. For a purchase decision, replace
them with your amortised cost per GPU-hour (hardware, power, cooling, rack space, support) using
`--price H200=... --price L40S=...`.

### Reading the result

- **Every option is ITL-bound.** Decode streams about 37 GB of FP8 weights per GPU per step (H100
  pair) or 75 GB (single H200). With a 50 ms ITL target, memory bandwidth decides how many users
  share a step. TTFT is never binding at 1.5 s.
- **The availability floor dominates at this scale.** Peak traffic needs less than one replica of
  most options, so `--min-replicas 2` sets the size. 2x H100 per replica gives the most headroom
  (80 users/replica, 18% busy at peak), but you pay for capacity you will not use until traffic
  grows about 5x.
- **1x H200 per replica** holds the FP8 model on one GPU (141 GB), avoids tensor-parallel
  communication, and gives the cheapest fleet with these placeholder prices.
- **4x L40S with an FP8 KV cache** is the PCIe option for sites without HGX servers. The FP8 KV
  cache doubles the sequences that fit in 48 GB cards. Without NVLink, tensor-parallel all-reduce
  overhead is folded into MBU here, so calibrate it (step 5) before committing.
- **INT4 on A100/L4** saves memory but runs W4A16 at BF16 tensor-core peak and still has to stream
  the weights each step; it lands mid-table.

## 4. Generate the deployment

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

`--max-num-seqs 36` caps the running batch at the SLO-safe concurrency, so overload turns into
queueing (visible in TTFT) instead of every user's ITL degrading. `deploy/k8s.yaml` contains an
OpenShift-compatible Deployment (restricted SCC: no fixed UID, all capabilities dropped,
`RuntimeDefault` seccomp), GPU node selector and toleration, `/health` probes with a 30-minute
startup budget for loading the weights, and a ClusterIP Service. Before applying: pin the image
by digest, point `--model-cache-pvc` at a pre-populated model cache (air-gapped clusters cannot
pull from the Hub), and mirror the image into the internal registry.

## 5. Sensitivity and validation plan

The efficiency defaults (MFU 0.5, MBU 0.7) are planning assumptions. Re-running with a pessimistic
MBU 0.55 and MFU 0.4:

| config | users/replica | replicas | GPUs | $/hour (example) |
|---|---|---|---|---|
| 1x H200 fp8 | 23 | 2 | 2 | 7.00 |
| 4x L40S fp8, kv fp8 | 18 | 2 | 8 | 8.00 |
| 2x A100-80GB awq | 12 | 3 | 6 | 10.80 |
| 2x H100-SXM fp8 | 56 | 2 | 4 | 12.00 |
| 8x L4 awq | 10 | 3 | 24 | 12.00 |

The ranking at the top holds, but the A100 and L4 options need a third replica. Before buying:

1. Deploy the generated manifest on one replica of the top two candidates.
2. Run `guidellm` at concurrencies 1, 8, 16, 32 and 48 with this request shape (1,500 in / 350 out).
3. `capplan calibrate benchmarks.json -m qwen2.5-72b -g H200 -q fp8` fits MFU/MBU to the
   measurements and reports residuals.
4. Re-run step 3 with `--mfu/--mbu` set to the fitted values, and size the fleet from those.
5. Re-check after enabling prefix caching. Shared RAG system prompts are not modeled and usually
   improve TTFT.

## 6. What this example leaves out

Tokenizer efficiency for Arabic (Arabic text often needs more tokens per word than English, so
measure token counts on your own corpus), p95 tail latency, guardrail and retrieval latency
outside the model server, and growth planning.

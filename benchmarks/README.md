# Benchmarks and calibration data

**Status: no measured results are committed yet.** Calibration against real hardware is pending.
The latency model is uncalibrated, and the project makes no claim that it matches any measurement.

## Collect data on a free T4

[`kaggle_t4_vllm_guidellm.ipynb`](kaggle_t4_vllm_guidellm.ipynb) runs end to end on a Kaggle or
Colab T4:

1. vLLM serves `Qwen/Qwen2.5-1.5B-Instruct` (FP16, `--max-model-len 4096`).
2. guidellm sweeps concurrency 1, 4, 8, 16 and 32 with 512 prompt and 128 output tokens.
3. `capplan calibrate` fits MFU/MBU and prints per-run residuals.
4. The notebook writes `results/benchmarks.json`, `results/environment.json` (versions, GPU,
   driver, flags), `results/calibration.json` and the vLLM server log. The log contains the
   "GPU KV cache size" line used to check the memory model.

## Adding results

Put each run in `benchmarks/results/<gpu>-<model>-<date>/` with the raw report and
`environment.json`. Then update [`docs/validation.md`](../docs/validation.md) with the fitted
MFU/MBU and the residuals as measured, including runs where the model fits poorly. Results from
others arrive through the "Benchmark submission" issue template.

## What a result must include

- GPU model, count and interconnect; driver and CUDA versions
- vLLM version and every non-default flag
- Request shape (prompt/output token distribution) and concurrency levels
- The raw guidellm or aiperf export, not only a summary

vllm serve google/gemma-2-9b-it \
  --served-model-name gemma-2-9b \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --dtype half \
  --port 8000

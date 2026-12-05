#!/bin/bash
# Local vLLM server used by the judge, the second coder and the clean benchmark (GPU 0 only).
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0
exec conda run --no-capture-output -n vllm python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-VL-8B-Instruct --port 8011 --host 127.0.0.1 \
  --max-model-len 8192 --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.70 \
  --max-num-seqs 16 --enable-prefix-caching --allowed-local-media-path /path/to/Pothole_Assessment_Pipeline

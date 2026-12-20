#!/bin/bash
# Start the vLLM server used for extraction and verification (4 GPUs with 80 GB each).
#
#   scripts/serve_model.sh <path or Hugging Face id of Qwen3.8-Flash-Next-FP8> [port]
set -e
MODEL_PATH="${1:?usage: serve_model.sh MODEL [PORT]}"
PORT="${2:-8000}"

# The CUDA toolkit that is installed with vLLM, when there is one.
CUDA="$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")/nvidia/cu13"
if [ -d "${CUDA}" ]; then
    export CUDA_HOME="${CUDA}" PATH="${CUDA}/bin:${PATH}" LD_LIBRARY_PATH="${CUDA}/lib:${LD_LIBRARY_PATH}"
fi
export VLLM_USE_FLASHINFER_SAMPLER=0
export GLOO_SOCKET_IFNAME=lo        # all ranks are on this machine

# The context must stay at 262144: a long paper needs more than 100,000 tokens of output.
exec vllm serve "${MODEL_PATH}" \
    --served-model-name qwen38-flash-next \
    --max-model-len 262144 \
    --reasoning-parser qwen3 \
    --enable-prefix-caching \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 64 \
    --port "${PORT}"

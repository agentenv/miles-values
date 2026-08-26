#!/bin/bash
# Bisect: run the EXACT SAO recipe (single rollout + separated critic +
# gae_adaptive + rollout-logprob ratio) on a 0.6B model, single node.
# If this trains, the SAO code path is fine and the 27B crash is a scale/config
# issue. If it dies the same silent death, the bug is in the critic path itself.
set -ex
pkill -9 sglang || true; sleep 2
ray stop --force || true; pkill -9 ray || true; sleep 3

export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-0.6B.sh"

MODEL_DIR=/data/models
DATA_DIR=/data/rl_data
VALUE_LOSS_TYPE=${VALUE_LOSS_TYPE:-mse}
OUTPUT_DIR=/data/runs/sao-bisect-06b
mkdir -p "${OUTPUT_DIR}"

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3-0.6B
   --ref-load ${MODEL_DIR}/Qwen3-0.6B_torch_dist
   --load ${OUTPUT_DIR}/checkpoints
)

ROLLOUT_ARGS=(
   --prompt-data ${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt --label-key label
   --apply-chat-template --rollout-shuffle
   --rm-type deepscaler
   --num-rollout 6
   --rollout-batch-size 8
   --n-samples-per-prompt 1
   --rollout-max-response-len 1024
   --rollout-temperature 1
   --global-batch-size 8
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
)

SAO_ARGS=(
   --advantage-estimator gae_adaptive
   --custom-config-path /data/configs/sao_gae.yaml
   --critic-lr 5e-6
   --critic-lr-warmup-iters 2
   --num-critic-only-steps 2
   --gamma 1.0
   --value-loss-type ${VALUE_LOSS_TYPE}
   --kl-loss-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-rollout-logprobs
)

if [ "${VALUE_LOSS_TYPE}" = "classification" ]; then
   SAO_ARGS+=(
      --value-num-bins 51
      --value-reward-range 0.0 1.0
      --value-target-type hl_gauss
      --hl-gauss-sigma-ratio 0.75
   )
fi

OPTIMIZER_ARGS=(
   --optimizer adam --lr 1e-6 --lr-decay-style constant
   --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
)

SGLANG_ARGS=(
   --rollout-num-gpus 4
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.6
   --sglang-disable-prefill-cuda-graph
)

MISC_ARGS=(
   --attention-dropout 0.0 --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
   --attention-backend flash
   --update-weight-transfer-mode broadcast
   --train-env-vars '{"PYTHONFAULTHANDLER":"1","TORCH_SHOW_CPP_STACKTRACES":"1"}'
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON=$(cat <<EOF_JSON
{
  "env_vars": {
    "PYTHONPATH": "/root/Megatron-LM/:/workspace/miles",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTHONFAULTHANDLER": "1"
  }
}
EOF_JSON
)

# actor 2 GPUs, critic 2 GPUs, rollout 4 GPUs -- same separated-critic shape
# as the 27B run, just small enough that scale cannot be the explanation.
ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 --actor-num-gpus-per-node 2 \
   --critic-num-nodes 1 --critic-num-gpus-per-node 2 \
   ${MODEL_ARGS[@]} ${CKPT_ARGS[@]} ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} ${SAO_ARGS[@]} ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} ${MISC_ARGS[@]} "$@"

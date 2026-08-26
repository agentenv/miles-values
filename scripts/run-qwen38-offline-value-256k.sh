#!/bin/bash
# Offline Qwen3.8-27B critic pretraining at the native 256K context window.
#
# Debug-train-only topology. Defaults preserve the 2+2 node smoke; formal
# value pretraining can use actor=1, critic=4 to put all 40 GPUs to work.
# Rank order is tp-cp-ep-dp-pp, so each TP4xCP2 replica stays entirely inside
# one 8-GPU node.  Only DP optimizer/gradient traffic crosses the 10Gbps link.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3.6-27B.sh"

MODEL_DIR=${MODEL_DIR:-/data/models}
OFFLINE_DATA_TEMPLATE=${OFFLINE_DATA_TEMPLATE:?set OFFLINE_DATA_TEMPLATE with a rollout_id placeholder}
NUM_ROLLOUT=${NUM_ROLLOUT:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-24}
ACTOR_NUM_NODES=${ACTOR_NUM_NODES:-2}
CRITIC_NUM_NODES=${CRITIC_NUM_NODES:-2}
RUN_TAG=${RUN_TAG:-qwen38-offline-value-256k}
OUTPUT_DIR=${OUTPUT_DIR:-/data/shared-runs/${RUN_TAG}}

TRAIN_ENV_VARS='{"PYTHONFAULTHANDLER":"1","TORCH_SHOW_CPP_STACKTRACES":"1","TORCH_DISABLE_ADDR2LINE":"1"}'
if [[ -n "${VALIDATION_START_ROLLOUT:-}" ]]; then
  TRAIN_ENV_VARS=$(printf '{"PYTHONFAULTHANDLER":"1","TORCH_SHOW_CPP_STACKTRACES":"1","TORCH_DISABLE_ADDR2LINE":"1","MILES_OFFLINE_VALIDATION_START_ROLLOUT":"%s"}' "${VALIDATION_START_ROLLOUT}")
fi
if [[ -n "${TRAIN_NCCL_SOCKET_IFNAME:-}" ]]; then
  TRAIN_ENV_VARS="${TRAIN_ENV_VARS%\}}"
  TRAIN_ENV_VARS+=$(printf ',"NCCL_SOCKET_IFNAME":"%s","NCCL_SOCKET_FAMILY":"AF_INET"}' "${TRAIN_NCCL_SOCKET_IFNAME}")
fi
if [[ -n "${TRAIN_NCCL_DEBUG:-}" ]]; then
  TRAIN_ENV_VARS="${TRAIN_ENV_VARS%\}}"
  TRAIN_ENV_VARS+=$(printf ',"NCCL_DEBUG":"%s"}' "${TRAIN_NCCL_DEBUG}")
fi
if [[ -n "${TRAIN_PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
  TRAIN_ENV_VARS="${TRAIN_ENV_VARS%\}}"
  TRAIN_ENV_VARS+=$(printf ',"PYTORCH_CUDA_ALLOC_CONF":"%s"}' "${TRAIN_PYTORCH_CUDA_ALLOC_CONF}")
fi

CKPT_ARGS=(
  --hf-checkpoint "${MODEL_DIR}/Qwen3.8-27B"
  --ref-load "${MODEL_DIR}/Qwen3.8-27B_torch_dist"
)
if [[ -n "${CRITIC_LOAD:-}" ]]; then
  CKPT_ARGS+=(--critic-load "${CRITIC_LOAD}")
fi
if [[ -n "${SAVE_INTERVAL:-}" ]]; then
  mkdir -p "${OUTPUT_DIR}"
  CKPT_ARGS+=(
    --load "${OUTPUT_DIR}/checkpoints"
    --save "${OUTPUT_DIR}/checkpoints"
    --critic-save "${OUTPUT_DIR}/critic_checkpoints"
    --save-interval "${SAVE_INTERVAL}"
  )
fi

python3 train_async.py \
  --actor-num-nodes "${ACTOR_NUM_NODES}" --actor-num-gpus-per-node 8 \
  --critic-num-nodes "${CRITIC_NUM_NODES}" --critic-num-gpus-per-node 8 \
  "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" \
  --prompt-data /data/rl_data/smoke/all3_24.jsonl \
  --input-key prompt --label-key label --metadata-key metadata \
  --load-debug-rollout-data "${OFFLINE_DATA_TEMPLATE}" \
  --disable-rollout-global-dataset \
  --rollout-num-gpus 0 --rollout-num-gpus-per-engine 1 \
  --use-dynamic-global-batch-size \
  --num-rollout "${NUM_ROLLOUT}" \
  --rollout-batch-size "${GLOBAL_BATCH_SIZE}" \
  --global-batch-size "${GLOBAL_BATCH_SIZE}" \
  --n-samples-per-prompt 1 \
  --rollout-max-response-len 262144 \
  --tensor-model-parallel-size 4 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 2 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --sequence-parallel \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --use-dynamic-batch-size \
  --balance-data \
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}" \
  --advantage-estimator gae_adaptive \
  --custom-config-path /data/configs/sao_gae.yaml \
  --critic-lambd 1.0 \
  --critic-lr "${CRITIC_LR:-1e-6}" \
  --critic-lr-warmup-iters "${CRITIC_LR_WARMUP_ITERS:-20}" \
  --num-critic-only-steps 1000000 \
  --num-critic-epochs 1 \
  --value-loss-type mse \
  --gamma 1.0 \
  --kl-loss-coef 0.0 \
  --entropy-coef 0.0 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --use-precision-aware-optimizer \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 \
  --attention-backend flash \
  --pin-rollout-manager-to-head \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "$@"

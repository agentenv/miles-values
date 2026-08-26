#!/bin/bash
# SAO RL, Qwen3.8-27B, 24 GPUs across 3 nodes.
#
#   n6  ACTOR    8 GPUs  TP=4 x DP=2   (also Ray head)
#   n7  CRITIC   8 GPUs  TP=4 x DP=2
#   n5  ROLLOUT  8 GPUs  8x 1-GPU sglang engines
#
# Why TP=4 x DP=2 rather than TP=8: TP must divide num_query_groups (=4), and
# TP=8 breaks Megatron's qwen3_5 output-gate path. DP=2 is what makes optimizer
# state shardable, so it fits on-GPU (~33GB/rank) instead of being paged to
# host RAM -- measured 10.9B params/rank at TP=4, i.e. ~65GB unsharded.
#
# This script is invoked INSIDE the head container by cluster.sh, with Ray
# already up. It runs train_async.py directly: no `ray job submit`, because
# that returns when its log websocket drops and would take the cluster with it.
set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3.6-27B.sh"   # identical arch to Qwen3.8-27B

MODEL_DIR=/data/models
DATA_DIR=/data/rl_data
VALUE_LOSS_TYPE=${VALUE_LOSS_TYPE:-mse}
RUN_TAG=${RUN_TAG:-sao3n-${VALUE_LOSS_TYPE}}
OUTPUT_DIR=/data/runs/${RUN_TAG}
mkdir -p "${OUTPUT_DIR}"

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3.8-27B
   --ref-load ${MODEL_DIR}/Qwen3.8-27B_torch_dist
   --load ${OUTPUT_DIR}/checkpoints
   --save ${OUTPUT_DIR}/checkpoints
   # --critic-save defaults to None, but save-interval still fires a critic
   # save at the end of the run, which then throws. Give it its own path.
   --critic-save ${OUTPUT_DIR}/critic_checkpoints
   --save-interval ${SAVE_INTERVAL:-10}
)

ROLLOUT_ARGS=(
   --prompt-data ${PROMPT_DATA:-${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl}
   --input-key prompt --label-key label
   --apply-chat-template --rollout-shuffle
   --rm-type ${RM_TYPE:-deepscaler}
   --num-rollout ${NUM_ROLLOUT:-6}
   --rollout-batch-size ${ROLLOUT_BATCH_SIZE:-16}
   --n-samples-per-prompt 1
   --rollout-max-response-len ${MAX_RESPONSE_LEN:-2048}
   --rollout-temperature 1
   --global-batch-size ${GLOBAL_BATCH_SIZE:-16}
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU:-8192}
)

# --- SAO ---
# (1) single rollout per prompt -> --n-samples-per-prompt 1
# (2) value model + length-adaptive, skip-observation GAE -> gae_adaptive
# (3) double-sided token-level clipping -> --use-rollout-logprobs makes the PPO
#     ratio pi_theta/pi_rollout directly (rollout policy IS the behavior proxy),
#     bounded by eps_clip / eps_clip_high.
SAO_ARGS=(
   --advantage-estimator gae_adaptive
   --custom-config-path /data/configs/sao_gae.yaml
   --critic-lr 5e-6
   --critic-lr-warmup-iters ${CRITIC_LR_WARMUP_ITERS:-2}
   --num-critic-only-steps ${NUM_CRITIC_ONLY_STEPS:-2}
   --gamma 1.0
   # Extra critic passes per rollout. Cheap relative to agentic
   # rollouts (30+ min each), and the critic is the weak link:
   # explained variance started at -144 on the first MSE run.
   --num-critic-epochs ${NUM_CRITIC_EPOCHS:-2}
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

# Optimizer state stays on GPU, sharded across DP=2 by the distributed
# optimizer (~33GB/rank). No --optimizer-cpu-offload: with DP=1 it had nothing
# to shard and paged ~131GB/rank to host RAM for no benefit.
OPTIMIZER_ARGS=(
   --optimizer adam --lr 1e-6 --lr-decay-style constant
   --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
   --use-precision-aware-optimizer
)

SGLANG_ARGS=(
   --rollout-num-gpus 8
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.8
   --sglang-disable-prefill-cuda-graph
)

MISC_ARGS=(
   --attention-dropout 0.0 --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
   --attention-backend flash
   --update-weight-transfer-mode broadcast
   --train-env-vars '{"PYTHONFAULTHANDLER":"1","TORCH_SHOW_CPP_STACKTRACES":"1"}'
)

if [ -n "${EVAL_PROMPT_DATA:-}" ]; then
   EVAL_ARGS=(
      --eval-interval ${EVAL_INTERVAL:-10}
      --eval-prompt-data frontier ${EVAL_PROMPT_DATA}
      --n-samples-per-eval-prompt 1
      --eval-max-response-len ${MAX_RESPONSE_LEN:-2048}
   )
else
   EVAL_ARGS=()
fi

python3 train_async.py \
   --actor-num-nodes 1 --actor-num-gpus-per-node 8 \
   --critic-num-nodes 1 --critic-num-gpus-per-node 8 \
   "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" "${SAO_ARGS[@]}" "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "$@"

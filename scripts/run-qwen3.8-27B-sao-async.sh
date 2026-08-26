#!/bin/bash
# SAO async training, 2 nodes, NO InfiniBand (10GbE LAN only):
#   n6 (10.30.20.18) = Ray head + TRAINING (actor + colocated critic, TP=8)
#   n7 (10.30.20.20) = ROLLOUT (sglang, 8 GPUs)
# Splitting this way is what makes a 27B actor + 27B critic fit: at TP=8 each
# model needs ~60GB/GPU, so ~120GB of the 141GB budget, leaving no room for a
# colocated sglang. Cross-node traffic is the ~54GB bf16 weight sync (~50s at
# the measured 8.6 Gbit/s) plus rollout tokens, and async overlaps it with
# generation.
#   VALUE_LOSS_TYPE=mse|classification  (default mse)
set -ex

WORKER_IP=${WORKER_IP:-10.30.20.20}
MASTER_ADDR=${MASTER_ADDR:-10.30.20.18}
SOCKET_IFNAME=${SOCKET_IFNAME:-enp86s0f1}

pkill -9 sglang || true; sleep 2
ray stop --force || true; pkill -9 ray || true; sleep 3
ssh -o StrictHostKeyChecking=no root@"${WORKER_IP}" 'docker rm -f miles_worker 2>/dev/null; true' || true

export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="localhost,127.0.0.1,${MASTER_ADDR},${WORKER_IP}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3.6-27B.sh"   # identical arch to Qwen3.8-27B

MODEL_DIR=/data/models
DATA_DIR=/data/rl_data
VALUE_LOSS_TYPE=${VALUE_LOSS_TYPE:-mse}
RUN_TAG=${RUN_TAG:-sao-async-${VALUE_LOSS_TYPE}}
OUTPUT_DIR=/data/runs/${RUN_TAG}
mkdir -p "${OUTPUT_DIR}"

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}/Qwen3.8-27B
   --ref-load ${MODEL_DIR}/Qwen3.8-27B_torch_dist
   --load ${OUTPUT_DIR}/checkpoints
   --save ${OUTPUT_DIR}/checkpoints
   --save-interval ${SAVE_INTERVAL:-10}
)

ROLLOUT_ARGS=(
   --prompt-data ${PROMPT_DATA:-${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl}
   --input-key prompt --label-key label
   --apply-chat-template --rollout-shuffle
   --rm-type ${RM_TYPE:-deepscaler}
   --num-rollout ${NUM_ROLLOUT:-4}
   --rollout-batch-size ${ROLLOUT_BATCH_SIZE:-16}
   --n-samples-per-prompt 1
   --rollout-max-response-len ${MAX_RESPONSE_LEN:-2048}
   --rollout-temperature 1
   --global-batch-size ${GLOBAL_BATCH_SIZE:-16}
   --balance-data
)

PERF_ARGS=(
   # TP must divide num_query_groups (=4), so TP=8 is invalid -- it breaks in
   # Megatron _apply_output_gate (gate.view) for the qwen3_5 output-gate path.
   # TP=4 x PP=2 gives the same 8-way split with valid GQA sharding.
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
# (1) single rollout per prompt          -> --n-samples-per-prompt 1
# (2) value model + length-adaptive GAE  -> gae_adaptive + critic flags
# (3) double-sided token-level clipping  -> --use-rollout-logprobs makes the PPO
#     ratio pi_theta/pi_rollout directly (rollout policy IS the behavior proxy,
#     no stored old-policy checkpoint), clipped by eps_clip/eps_clip_high.
SAO_ARGS=(
   --advantage-estimator gae_adaptive
   --custom-config-path /data/configs/sao_gae.yaml
   # Separated critic (NOT --colocate-critic): with 16 GPUs the critic gets its
   # own 4, so nothing time-shares. Avoids the colocate sleep/wake path, whose
   # CPU weight backup only refreshes for the critic (actor.py sleep()) and
   # desyncs for the actor across a process-group reload.
   --critic-lr 5e-6
   # Must stay below the total number of steps (num-rollout), else Megatron
   # asserts lr_warmup_steps < lr_decay_steps. Keep small for short smokes.
   --critic-lr-warmup-iters ${CRITIC_LR_WARMUP_ITERS:-10}
   --num-critic-only-steps ${NUM_CRITIC_ONLY_STEPS:-2}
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
   # Offload optimizer state to host (DP=1 means the distributed optimizer has
   # nothing to shard, so it is ~131GB/rank). The async pinned-memory transfer
   # (--overlap-cpu-optimizer-d2h-h2d) and --use-precision-aware-optimizer are
   # deliberately OFF: the 0.6B bisect ran the same SAO recipe without them and
   # trained cleanly, while every 27B run with them SIGKILLs mid-critic-step.
   # Megatron requires --use-precision-aware-optimizer alongside cpu offload.
   # --overlap-cpu-optimizer-d2h-h2d (async pinned-memory D2H/H2D) is left OFF:
   # it is the prime suspect for the silent SIGKILL mid-critic-step, and the
   # 0.6B bisect trained fine without any of this machinery.
   # No host offload at all: keep optimizer state on the GPU in reduced
   # precision (~6B/param => ~65GB/rank at 10.9B params/rank). Removing
   # --optimizer-cpu-offload removes every pinned-host-memory code path,
   # which is the last difference from the 0.6B bisect that trained fine.
   --use-precision-aware-optimizer
)

SGLANG_ARGS=(
   --rollout-num-gpus 8
   # 1 GPU per engine (8 independent engines). TP=2 shards the 16 linear-attn
   # KV heads and hits a broken Triton wrapper in sglang fla kernels during
   # decode CUDA-graph capture (make_kwargs_wrapper/map_dataclass_to_tuple).
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.8
   --sglang-disable-prefill-cuda-graph
)

MISC_ARGS=(
   --attention-dropout 0.0 --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
   --attention-backend flash
   --update-weight-transfer-mode broadcast
   # actor_group.py builds its own env for training actors, so runtime-env
   # vars do not reach them; pass fault diagnostics explicitly.
   --train-env-vars '{"PYTHONFAULTHANDLER":"1","TORCH_SHOW_CPP_STACKTRACES":"1","NCCL_DEBUG":"WARN"}'
)

ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 \
  --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
sleep 5

# Bring up the rollout node as a Ray worker inside the same image.
ssh -o StrictHostKeyChecking=no root@"${WORKER_IP}" \
  "bash /data/miles_docker.sh miles_worker detach 'ray start --address=${MASTER_ADDR}:6379 --num-gpus 8 --node-ip-address ${WORKER_IP} --disable-usage-stats --block'"
sleep 30
ray status || true

RUNTIME_ENV_JSON=$(cat <<EOF_JSON
{
  "env_vars": {
    "PYTHONPATH": "/root/Megatron-LM/:/workspace/miles",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "no_proxy": "localhost,127.0.0.1,${MASTER_ADDR},${WORKER_IP}",
    "NCCL_SOCKET_IFNAME": "${SOCKET_IFNAME}",
    "GLOO_SOCKET_IFNAME": "${SOCKET_IFNAME}",
    "TP_SOCKET_IFNAME": "${SOCKET_IFNAME}",
    "NCCL_IB_DISABLE": "1",
    "NCCL_NET": "Socket",
    "NCCL_NVLS_ENABLE": "0",
    "PYTHONFAULTHANDLER": "1",
    "NCCL_DEBUG": "WARN",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"
  }
}
EOF_JSON
)

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 --actor-num-gpus-per-node 4 \
   --critic-num-nodes 1 --critic-num-gpus-per-node 4 \
   ${MODEL_ARGS[@]} ${CKPT_ARGS[@]} ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} ${SAO_ARGS[@]} ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} ${MISC_ARGS[@]} "$@"

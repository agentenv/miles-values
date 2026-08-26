#!/bin/bash
set -euo pipefail

RUN_TAG=qwen38-value-pretrain-secrl-tb21-native-256k-v4
OUTPUT_DIR=/data/shared-runs/${RUN_TAG}
LOG=/data/shared-runs/${RUN_TAG}.log
PID_FILE=/data/shared-runs/${RUN_TAG}.pid
DATA_ROOT=/data/shared-runs/offline-data/qwen38-secrl-tb21-native-256k-combined-v4

test -f "${DATA_ROOT}/manifest.json"
if [[ -f "${PID_FILE}" ]] && kill -0 "$(<"${PID_FILE}")" 2>/dev/null; then
  echo "already_running pid=$(<"${PID_FILE}") log=${LOG}"
  exit 0
fi

cd /workspace/miles
nohup env \
  MILES_NODE_ORDER='100.121.209.47,100.96.8.101,100.114.195.81,100.106.67.1,100.100.119.77' \
  OFFLINE_DATA_TEMPLATE="${DATA_ROOT}/data_{rollout_id}.pt" \
  NUM_ROLLOUT=123 \
  VALIDATION_START_ROLLOUT=110 \
  GLOBAL_BATCH_SIZE=24 \
  ACTOR_NUM_NODES=1 \
  CRITIC_NUM_NODES=4 \
  MAX_TOKENS_PER_GPU=16384 \
  SAVE_INTERVAL=1000000 \
  RUN_TAG="${RUN_TAG}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  TRAIN_NCCL_SOCKET_IFNAME='eno3,enp86s0f1' \
  TRAIN_NCCL_DEBUG=WARN \
  bash /workspace/miles/scripts/run-qwen38-offline-value-256k.sh \
  >"${LOG}" 2>&1 &
PID=$!
echo "${PID}" >"${PID_FILE}"
echo "started pid=${PID} log=${LOG} output=${OUTPUT_DIR}"

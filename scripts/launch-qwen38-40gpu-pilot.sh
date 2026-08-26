#!/bin/bash
set -euo pipefail

PILOT_ROOT=/data/shared-runs/offline-data/qwen38-40gpu-topology-pilot-v4
SOURCE_BATCH=/data/shared-runs/offline-data/tb21-old-native-qwen38-256k-v4/train/data_3.pt
PILOT_BATCH=${PILOT_ROOT}/data_0.pt
LOG=/data/shared-runs/qwen38-value-40gpu-topology-pilot-v5.log
PID_FILE=${PILOT_ROOT}/driver-v5.pid

test -f "${SOURCE_BATCH}"
mkdir -p "${PILOT_ROOT}"
if [[ -e "${PILOT_BATCH}" || -L "${PILOT_BATCH}" ]]; then
  [[ "$(readlink -f "${PILOT_BATCH}")" == "$(readlink -f "${SOURCE_BATCH}")" ]]
else
  ln -s "${SOURCE_BATCH}" "${PILOT_BATCH}"
fi

if [[ -f "${PID_FILE}" ]] && kill -0 "$(<"${PID_FILE}")" 2>/dev/null; then
  echo "already_running pid=$(<"${PID_FILE}") log=${LOG}"
  exit 0
fi

cd /workspace/miles
nohup env \
  MILES_NODE_ORDER='100.121.209.47,100.96.8.101,100.114.195.81,100.106.67.1,100.100.119.77' \
  OFFLINE_DATA_TEMPLATE="${PILOT_ROOT}/data_{rollout_id}.pt" \
  NUM_ROLLOUT=1 \
  GLOBAL_BATCH_SIZE=24 \
  ACTOR_NUM_NODES=1 \
  CRITIC_NUM_NODES=4 \
  MAX_TOKENS_PER_GPU=16384 \
  RUN_TAG=qwen38-value-40gpu-topology-pilot-v5 \
  TRAIN_NCCL_SOCKET_IFNAME='eno3,enp86s0f1' \
  TRAIN_NCCL_DEBUG=INFO \
  bash /workspace/miles/scripts/run-qwen38-offline-value-256k.sh \
  >"${LOG}" 2>&1 &
PID=$!
echo "${PID}" >"${PID_FILE}"
echo "started pid=${PID} log=${LOG} batch=${SOURCE_BATCH}"

#!/usr/bin/env bash

set -euo pipefail

GPU_IDS_RAW="${1:-1}"
MEMORY_LIMIT_MB="${MEMORY_LIMIT_MB:-45000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
PORT="${PORT:-29500}"
EXTRA_ARGS=("${@:2}")

ROOT_DIR="/home/zbh/opera"
ENV_SETUP="/home/zbh/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="PETR"
CONFIG="configs/petr/petr_r50_16x2_100e_crowdpose_local.py"
WORK_DIR="work_dirs/petr_r50_crowdpose_local"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'nvidia-smi not found\n' >&2
    exit 1
fi

if [ ! -f "$ENV_SETUP" ]; then
    printf 'Conda setup script not found: %s\n' "$ENV_SETUP" >&2
    exit 1
fi

if [ ! -f "$ROOT_DIR/$CONFIG" ]; then
    printf 'Config not found: %s\n' "$ROOT_DIR/$CONFIG" >&2
    exit 1
fi

IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_RAW"
GPU_COUNT="${#GPU_IDS[@]}"

if [ "$GPU_COUNT" -eq 0 ]; then
    printf 'No GPU ids provided\n' >&2
    exit 1
fi

while true; do
    NOW="$(date '+%F %T')"
    ALL_READY=1

    for GPU_ID in "${GPU_IDS[@]}"; do
        USED_MB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((GPU_ID + 1))p" | tr -d '[:space:]')"

        if [ -z "$USED_MB" ]; then
            printf 'GPU %s not found\n' "$GPU_ID" >&2
            exit 1
        fi

        printf '[%s] GPU %s memory used: %s MiB (threshold: %s MiB)\n' "$NOW" "$GPU_ID" "$USED_MB" "$MEMORY_LIMIT_MB"

        if [ "$USED_MB" -gt "$MEMORY_LIMIT_MB" ]; then
            ALL_READY=0
        fi
    done

    if [ "$ALL_READY" -eq 1 ]; then
        printf '[%s] GPUs %s are available, starting training\n' "$NOW" "$GPU_IDS_RAW"
        break
    fi

    sleep "$CHECK_INTERVAL_SEC"
done

source "$ENV_SETUP"
conda activate "$ENV_NAME"

cd "$ROOT_DIR"

if [ "$GPU_COUNT" -eq 1 ]; then
    CUDA_VISIBLE_DEVICES="$GPU_IDS_RAW" python tools/train.py "$CONFIG" --work-dir "$WORK_DIR" "${EXTRA_ARGS[@]}"
else
    CUDA_VISIBLE_DEVICES="$GPU_IDS_RAW" PORT="$PORT" bash tools/dist_train.sh "$CONFIG" "$GPU_COUNT" --work-dir "$WORK_DIR" "${EXTRA_ARGS[@]}"
fi

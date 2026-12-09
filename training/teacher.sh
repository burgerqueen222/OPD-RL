#!/usr/bin/env bash
set -euo pipefail
: "${TEACHER_MODEL:?Set TEACHER_MODEL to the Qwen3-14B model directory}"
exec python -m sglang.launch_server --model-path "$TEACHER_MODEL" \
    --host "${TEACHER_HOST:-127.0.0.1}" --port "${TEACHER_PORT:-31964}" \
    --dtype bfloat16 --context-length "${MAX_CONTEXT_TOKENS:-4096}" \
    --mem-fraction-static 0.86 --max-running-requests 64 --attention-backend flashinfer

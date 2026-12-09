#!/usr/bin/env bash
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/slime-image/env.sh
: "${OPD_WORK_DIR:?Set OPD_WORK_DIR to the run directory with patched slime/ and train.jsonl}"
cd "$OPD_WORK_DIR"
export SLIME_ROOT="$PWD/slime"
export STUDENT_MODEL=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
export TEACHER_MODEL=/root/autodl-tmp/models/Qwen3-14B
export TEACHER_URL=http://127.0.0.1:31964/generate
export OPD_COLOCATED_TEACHER=http://127.0.0.1:31964
export TRAIN_DATA="$PWD/train.jsonl"
export SAVE_DIR="$PWD/checkpoint"
export MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-4096}"

if curl -fsS --max-time 2 "$OPD_COLOCATED_TEACHER/model_info" >/dev/null 2>&1; then
    echo "Port 31964 is already serving a model" >&2
    exit 2
fi
python -m sglang.launch_server --model-path "$TEACHER_MODEL" --host 127.0.0.1 --port 31964 \
    --dtype bfloat16 --context-length "$MAX_CONTEXT_TOKENS" --mem-fraction-static 0.55 \
    --max-running-requests 64 --attention-backend flashinfer --disable-cuda-graph \
    --enable-memory-saver --enable-weights-cpu-backup > teacher.log 2>&1 &
teacher_pid=$!
trap 'kill "$teacher_pid" 2>/dev/null || true; wait "$teacher_pid" 2>/dev/null || true' EXIT

ready=0
for ((i=0;i<240;i++)); do
    kill -0 "$teacher_pid" || break
    if curl -fsS --max-time 2 "$OPD_COLOCATED_TEACHER/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 2
done
if (( ! ready )); then
    tail -30 teacher.log
    exit 1
fi
curl -fsS --max-time 180 -H 'Content-Type: application/json' -d '{}' \
    "$OPD_COLOCATED_TEACHER/release_memory_occupation"
SAVE_INTERVAL=25 bash "$here/train.sh" --no-save-optim

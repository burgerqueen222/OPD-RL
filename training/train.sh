#!/usr/bin/env bash
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${SLIME_ROOT:?Set SLIME_ROOT to the patched Slime checkout}"
: "${MEGATRON_ROOT:?Set MEGATRON_ROOT to Megatron-LM}"
: "${STUDENT_MODEL:?Set STUDENT_MODEL to the Qwen3-4B-Instruct-2507 checkpoint}"
: "${TEACHER_MODEL:?Set TEACHER_MODEL to the Qwen3-14B checkpoint or tokenizer files}"
: "${TEACHER_URL:?Set TEACHER_URL to the Qwen3-14B SGLang /generate endpoint}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the absolute prepared JSONL path}"
: "${SAVE_DIR:?Set SAVE_DIR to the absolute output checkpoint directory}"

python - "$TRAIN_DATA" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as file:
    prompts = [json.loads(line)["messages"][0]["content"] for line in file if line.strip()]
if len(prompts) != 500 or len(set(prompts)) != 500:
    raise SystemExit("Expected exactly 500 distinct training prompts")
PYTHON

vocab_size=$(python - "$STUDENT_MODEL" "$TEACHER_MODEL" "$TEACHER_URL" <<'PY'
import sys
import httpx
from transformers import AutoConfig, AutoTokenizer

student, teacher, url = sys.argv[1:]
s, t = (AutoTokenizer.from_pretrained(path).get_vocab() for path in (student, teacher))
assert s == t, "OPD requires identical token-to-ID maps"
vocab = AutoConfig.from_pretrained(student).vocab_size
assert vocab == AutoConfig.from_pretrained(teacher).vocab_size, "Model vocab sizes differ"
info = httpx.get(url.rstrip("/").removesuffix("/generate") + "/server_info", timeout=15).raise_for_status().json()
assert info["max_running_requests"] == 64 and not info["speculative_algorithm"]
assert info["model_path"].rstrip("/").endswith("/Qwen3-14B") or info["model_path"] == "Qwen3-14B"
print(vocab)
PY
)

export PYTHONPATH="$SLIME_ROOT:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
source "$SLIME_ROOT/scripts/models/qwen3-4B-Instruct-2507.sh"
max_response="${MAX_RESPONSE_TOKENS:-2048}"
max_context="${MAX_CONTEXT_TOKENS:-4096}"
cd "$SLIME_ROOT"
python "$here/run_driver.py" "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$STUDENT_MODEL" --load "$STUDENT_MODEL" \
    --save "$SAVE_DIR" --save-interval "${SAVE_INTERVAL:-10}" \
    --actor-num-nodes 1 --actor-num-gpus-per-node 1 --colocate \
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
    --prompt-data "$TRAIN_DATA" --input-key messages --label-key label --apply-chat-template \
    --rollout-shuffle --rollout-seed 42 --seed 1234 \
    --num-rollout 25 --rollout-batch-size 20 --over-sampling-batch-size 20 \
    --n-samples-per-prompt 4 --global-batch-size 80 \
    --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 \
    --rollout-max-response-len "$max_response" --rollout-max-context-len "$max_context" \
    --custom-rm-path slime.rollout.sparse_opd.reward_func --rm-url "$TEACHER_URL" \
    --advantage-estimator grpo --use-opd --opd-type sglang --opd-vocab-size "$vocab_size" \
    --opd-top-k "${OPD_TOP_K:-32}" --opd-grpo-coef "${GRPO_COEF:-1.0}" --opd-kl-coef "${OPD_KL_COEF:-0.1}" \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
    --attention-backend unfused --attention-dropout 0 --hidden-dropout 0 --no-gradient-accumulation-fusion \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-dynamic-batch-size --max-tokens-per-gpu "$max_context" --log-probs-chunk-size 256 \
    --rollout-num-gpus-per-engine 1 --sglang-server-concurrency 64 --sglang-max-running-requests 64 \
    --sglang-mem-fraction-static 0.30 --sglang-context-length "$max_context" \
    --sglang-attention-backend flashinfer --sglang-disable-cuda-graph \
    --skip-eval-before-train "$@"

import asyncio
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer

model, port = sys.argv[1:]
root = Path(model).name
manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
data = Path(os.environ.get(
    "OPD_TEST_DATA",
    "/root/autodl-tmp/slime-work/datasets/DeepScaleR-test-285/test.jsonl",
))
raw_data = data.read_bytes()
if hashlib.sha256(raw_data).hexdigest() != manifest["sha256"]:
    raise ValueError(f"Unexpected test set contents: {data}")
rows = [json.loads(line) for line in raw_data.splitlines() if line.strip()]
tokenizer = AutoTokenizer.from_pretrained(model)
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n\nSolve the problem and put your final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True,
    )
    for row in rows
]
longest_prompt = max(map(len, tokenizer(prompts, add_special_tokens=False)["input_ids"]))
print(f"{root} longest prompt: {longest_prompt} tokens", flush=True)
concurrency = 64
params = {"temperature": 0, "max_new_tokens": 8192, "skip_special_tokens": True}

async def generate():
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=1800) as client:
        info = (await client.get("/server_info")).raise_for_status().json()
        Path(root + ".server.json").write_text(json.dumps(info, indent=2))
        assert info.get("max_running_requests") == concurrency, info.get("max_running_requests")
        assert not info.get("speculative_algorithm"), info.get("speculative_algorithm")
        assert longest_prompt + params["max_new_tokens"] < info["context_length"]
        async def request(prompt, sampling_params):
            response = await client.post("/generate", json={"text": prompt, "sampling_params": sampling_params})
            if response.is_error:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
            return response.json()

        await request(prompts[0], {**params, "max_new_tokens": 16})
        start = time.monotonic()
        completed = 0
        with Path(root + ".predictions.jsonl").open("w") as output:
            async def evaluate(index):
                nonlocal completed
                async with semaphore:
                    begin = time.monotonic()
                    response = await request(prompts[index], params)
                    elapsed = time.monotonic() - begin
                    meta = response["meta_info"]
                    record = dict(
                        index=index, id=rows[index]["unique_id"], subject=rows[index]["subject"],
                        answer=rows[index]["answer"], text=response["text"],
                        prompt_tokens=meta["prompt_tokens"], output_tokens=meta["completion_tokens"],
                        finish_reason=meta["finish_reason"]["type"], seconds=elapsed,
                    )
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    completed += 1
                    if completed % 25 == 0 or completed == 1:
                        print(f"{root} {completed}/{len(rows)} elapsed={time.monotonic()-start:.1f}s", flush=True)
                    return record

            results = await asyncio.gather(*(evaluate(i) for i in range(len(rows))))
        wall = time.monotonic() - start
        return results, wall

records, wall_seconds = asyncio.run(generate())
sys.path.insert(0, "/opt/slime-image/slime/slime/rollout/rm_hub")
from math_utils import extract_answer, grade_answer_mathd, grade_answer_sympy

for record in records:
    answer_text = record["text"].rsplit("</think>", 1)[-1]
    answer = extract_answer(answer_text)
    reference = record["answer"]
    record["extracted"] = answer
    record["correct"] = bool(answer is not None and (
        grade_answer_mathd(answer, reference) or grade_answer_sympy(answer, reference)
    ))

total = len(records)
correct = sum(row["correct"] for row in records)
tokens = sum(row["output_tokens"] for row in records)
metrics = dict(
    model=root, dataset="DeepScaleR-test-285", examples=total, correct=correct,
    accuracy=correct/total, concurrency=concurrency, speculative_decoding=False,
    sampling=params, wall_seconds=wall_seconds, requests_per_second=total/wall_seconds,
    output_tokens=tokens, output_tokens_per_second=tokens/wall_seconds,
    latency_p50_seconds=statistics.median(row["seconds"] for row in records),
    latency_p95_seconds=statistics.quantiles([row["seconds"] for row in records], n=100)[94],
    mean_output_tokens=tokens/total,
    truncated=sum(row["finish_reason"] == "length" for row in records),
    unparsed=sum(row["extracted"] is None for row in records),
)
Path(root + ".graded.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
Path(root + ".summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics), flush=True)

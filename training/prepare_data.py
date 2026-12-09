"""Build Slime prompt data from the pinned DeepScaleR source."""
import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = args.source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4":
    parser.error("Use the original DeepScaleR source revision recorded for DeepScaleR-test-285")
rows = json.loads(raw)
manifest = json.loads((Path(__file__).resolve().parents[1] / "evaluation/manifest.json").read_text())
held_indices = {int(key.removeprefix("deepscaler-")) for key in manifest["holdout_ids"]}
assert len(held_indices) == manifest["rows"] == 285

def normalize(problem):
    return " ".join(unicodedata.normalize("NFKC", problem).split())

held_problems = {normalize(rows[i]["problem"]) for i in held_indices}
eligible = [
    row for index, row in enumerate(rows)
    if index not in held_indices and normalize(row["problem"]) not in held_problems
]
# Sample unique problems even if the source includes duplicated rows.
unique = {normalize(row["problem"]): row for row in reversed(eligible)}
selected = random.Random(42).sample(list(unique.values()), 500)
with args.output.open("x") as output:
    for row in selected:
        question = row["problem"] + "\n\nSolve the problem and put your final answer in \\boxed{}."
        sample = {"messages": [{"role": "user", "content": question}], "label": str(row["answer"])}
        output.write(json.dumps(sample, ensure_ascii=False) + "\n")
print(f"Prepared {len(selected)} distinct training prompts (seed 42)")

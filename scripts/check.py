import argparse
import json
import time
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080")
p.add_argument("--budget", type=int, default=65536)
p.add_argument("--out", type=Path)
a = p.parse_args()
item = json.loads(
    (Path(__file__).resolve().parents[1] / "examples/route.json").read_text()
)
messages = [
    {
        "role": "system",
        "content": "Calculate the exact answer. Output only the final value, without a label, explanation, units, or surrounding punctuation. Do not invent multiple-choice letters.",
    },
    {"role": "user", "content": item["prompt"]},
]
payload = {
    "messages": messages,
    "temperature": 0,
    "max_tokens": a.budget + 64,
    "cache_prompt": False,
}
start = time.monotonic()
req = urllib.request.Request(
    a.url + "/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=7200) as f:
    r = json.load(f)
answer = r["choices"][0]["message"].get("content", "").strip()
result = {
    "answer": answer,
    "expected": item["expected"],
    "correct": answer == item["expected"],
    "completion_tokens": r["usage"]["completion_tokens"],
    "seconds": round(time.monotonic() - start, 3),
    "tokens_per_second": r.get("timings", {}).get("predicted_per_second"),
    "finish_reason": r["choices"][0]["finish_reason"],
}
print(json.dumps(result, indent=2))
if a.out:
    a.out.write_text(json.dumps(r, indent=2) + "\n")
raise SystemExit(0 if result["correct"] else 1)

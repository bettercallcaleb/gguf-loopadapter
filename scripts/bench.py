import argparse
import json
import os
import signal
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(description="Paired deterministic regression panel")
p.add_argument("--server", type=Path, required=True)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--models", type=Path, default=Path("out"))
p.add_argument("--out", type=Path, required=True)
p.add_argument(
    "--passes", type=int, nargs="+", choices=(1, 2, 3, 4), default=[1, 2, 3, 4]
)
p.add_argument("--budget", type=int, default=2048)
p.add_argument("--context", type=int, default=4096)
p.add_argument("--port", type=int, default=18339)
p.add_argument("--timeout", type=int, default=120)
p.add_argument("--limit", type=int, default=8)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
if (a.out / "results.jsonl").exists():
    p.error("Output already contains results; select a new output directory")
if a.context < a.budget + 1024 or a.limit < 1:
    p.error("Use a positive panel size and context at least budget + 1024")
panel = json.loads(
    (Path(__file__).resolve().parents[1] / "examples/panel.json").read_text()
)[: a.limit]
(a.out / "protocol.json").write_text(
    json.dumps(
        {
            "passes": a.passes,
            "budget": a.budget,
            "context": a.context,
            "temperature": 0,
            "seed": 17,
            "timeout_seconds": a.timeout,
            "n_questions": len(panel),
            "cache_prompt": False,
        },
        indent=2,
    )
    + "\n"
)
url = f"http://127.0.0.1:{a.port}"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")


def req(path, data=None, timeout=10):
    r = urllib.request.Request(
        url + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def stop(s):
    s.terminate()
    try:
        s.wait(timeout=10)
    except subprocess.TimeoutExpired:
        s.kill()
        s.wait()


def interrupted(sig, frame):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, interrupted)
results = []
for t in a.passes:
    model = a.base if t == 1 else a.models / f"loop-t{t}.gguf"
    cmd = [
        str(a.server.resolve()),
        "-m",
        str(model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "-c",
        str(a.context),
        "-np",
        "1",
        "-ngl",
        "999",
        "-t",
        "8",
        "--seed",
        "17",
        "--jinja",
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        "--reasoning-budget",
        str(a.budget),
        "--no-webui",
        "-lv",
        "4",
    ]
    if t > 1:
        cmd += ["--lora", str((a.models / f"loop-t{t}-lora.gguf").resolve())]
    with (a.out / f"t{t}.log").open("w") as log:
        s = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(90):
                if s.poll() is not None:
                    raise RuntimeError(f"T={t} server exited")
                try:
                    if req("/health", timeout=2).get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("startup timeout")
            mem = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            print(f"READY T={t} VRAM={mem} MiB", flush=True)
            for i, item in enumerate(panel):
                msg = [
                    {
                        "role": "system",
                        "content": "Calculate the exact answer. Output only the final value, without a label, explanation, units, or surrounding punctuation. Do not invent multiple-choice letters.",
                    },
                    {"role": "user", "content": item["prompt"]},
                ]
                start = time.monotonic()
                try:
                    r = req(
                        "/v1/chat/completions",
                        {
                            "messages": msg,
                            "temperature": 0,
                            "max_tokens": a.budget + 64,
                            "cache_prompt": False,
                        },
                        timeout=a.timeout,
                    )
                    choice = r["choices"][0]
                    answer = (choice["message"].get("content") or "").strip()
                    row = {
                        "passes": t,
                        "index": i,
                        "id": item["id"],
                        "seed": item["seed"],
                        "group": item["group"],
                        "expected": str(item["expected"]),
                        "answer": answer,
                        "correct": answer.casefold()
                        == str(item["expected"]).strip().casefold(),
                        "tokens": r["usage"]["completion_tokens"],
                        "seconds": round(time.monotonic() - start, 3),
                        "tps": r["timings"]["predicted_per_second"],
                        "finish": choice["finish_reason"],
                        "vram_mib": int(mem),
                    }
                except Exception as e:
                    row = {
                        "passes": t,
                        "index": i,
                        "id": item["id"],
                        "seed": item["seed"],
                        "group": item["group"],
                        "expected": str(item["expected"]),
                        "answer": "",
                        "correct": False,
                        "error": str(e),
                        "seconds": round(time.monotonic() - start, 3),
                        "finish": "error",
                        "vram_mib": int(mem),
                    }
                results.append(row)
                with (a.out / "results.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"T={t} {i + 1}/{len(panel)} {row['answer']!r} expected {row['expected']} tokens={row.get('tokens')} sec={row['seconds']} {row['finish']}",
                    flush=True,
                )
                if row["finish"] == "error":
                    break
        finally:
            stop(s)
    rr = [r for r in results if r["passes"] == t]
    print(f"DONE T={t} {sum(r['correct'] for r in rr)}/{len(rr)}", flush=True)
(a.out / "summary.json").write_text(
    json.dumps(
        {
            str(t): {
                "n": len(rs),
                "expected_n": len(panel),
                "errors": sum(r["finish"] == "error" for r in rs),
                "completed": sum(r["finish"] != "error" for r in rs),
                "correct": sum(r["correct"] for r in rs),
                "mean_tokens": statistics.mean(r["tokens"] for r in rs if "tokens" in r)
                if any("tokens" in r for r in rs)
                else None,
            }
            for t in a.passes
            if (rs := [r for r in results if r["passes"] == t])
        },
        indent=2,
    )
    + "\n"
)

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible public benchmark suite (HumanEval, GSM8K, MT-Bench) for oMLX.

Environment variables:
  OMLX_BASE_URL       Default: http://127.0.0.1:8000
  OMLX_API_KEY        Optional Bearer token (if auth enabled on oMLX)
  OMLX_MODEL          Default: Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit
  OMLX_SERVER_LOG     Default: ~/.omlx/logs/server.log
  BENCH_OUT           Default: ./bench_public_results.json

Usage:
  python3 benchmarks/bench_public_suite.py <label> [n_humaneval=20] [n_gsm8k=20]
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict

from datasets import load_dataset

BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("OMLX_MODEL", "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit")
API_KEY = os.environ.get("OMLX_API_KEY", "")
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"

SERVER_LOG = os.path.expanduser(os.environ.get("OMLX_SERVER_LOG", "~/.omlx/logs/server.log"))
OUT_PATH = os.environ.get("BENCH_OUT", str(pathlib.Path.cwd() / "bench_public_results.json"))
MT_BENCH_CACHE = pathlib.Path.home() / ".cache" / "omlx-turbo-bench" / "mt_bench_questions.jsonl"
MT_BENCH_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)

# Official FastChat MT-Bench temperatures per category
MT_TEMPS = {
    "writing": 0.7,
    "roleplay": 0.7,
    "extraction": 0.0,
    "math": 0.0,
    "coding": 0.0,
    "reasoning": 0.0,
    "stem": 0.1,
    "humanities": 0.1,
}


def ensure_mt_bench_questions() -> pathlib.Path:
    if MT_BENCH_CACHE.exists():
        return MT_BENCH_CACHE
    MT_BENCH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MT_BENCH_URL, MT_BENCH_CACHE)
    return MT_BENCH_CACHE


def call_chat(messages: list[dict], temp: float, max_tokens: int) -> dict:
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
    }
    if temp > 0.0:
        payload["top_p"] = 0.95
    log_pos = os.path.getsize(SERVER_LOG) if os.path.exists(SERVER_LOG) else 0
    t0 = time.perf_counter()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=HEADERS,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    wall_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    usage = data.get("usage", {})

    mtp = None
    decode_tps = usage.get("generation_tokens_per_second")
    timing_source = "usage" if decode_tps is not None else None
    if os.path.exists(SERVER_LOG):
        with open(SERVER_LOG, "rb") as f:
            f.seek(log_pos)
            chunk = f.read().decode("utf-8", errors="replace")
        for line in chunk.splitlines():
            m = re.search(
                r"MTP\[\d+\].*tokens=(\d+) cycles=(\d+) tok/cycle=([0-9.]+) "
                r"accept=(\d+)/(\d+) \(([0-9.]+)%\).*timing\[backbone=([0-9.]+)ms "
                r"mtp=([0-9.]+)ms sample=([0-9.]+)ms cache=([0-9.]+)ms",
                line,
            )
            if m:
                toks, cyc, bb = int(m.group(1)), int(m.group(2)), float(m.group(7))
                mtp = {
                    "tokens": toks,
                    "cycles": cyc,
                    "tok_per_cyc": float(m.group(3)),
                    "accept_pct": float(m.group(6)),
                    "backbone_ms": bb,
                    "mtp_ms": float(m.group(8)),
                    "sample_ms": float(m.group(9)),
                    "cache_ms": float(m.group(10)),
                    "ms_per_cyc": bb / max(1, cyc),
                }
            m2 = re.search(r"generation:\s*([0-9.]+)\s*tok/s", line)
            if m2 and decode_tps is None:
                decode_tps = float(m2.group(1))
                timing_source = "server_log"

    comp_toks = int(usage.get("completion_tokens", 0))
    if decode_tps is None and mtp and mtp["backbone_ms"] > 0:
        decode_ms = mtp["backbone_ms"] + mtp["mtp_ms"] + mtp["sample_ms"] + mtp["cache_ms"]
        decode_tps = mtp["tokens"] / (decode_ms / 1000.0)
        timing_source = "mtp_total"
    elif decode_tps is None:
        decode_tps = comp_toks / max(0.001, wall_s)
        timing_source = "wall_fallback"

    decode_s = comp_toks / decode_tps if (comp_toks > 0 and decode_tps > 0) else wall_s
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp_toks,
        "wall_s": round(wall_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tps": round(float(decode_tps), 2),
        "timing_source": timing_source,
        "mtp": mtp,
        "reasoning": reasoning,
        "content": content,
    }


def extract_python_code(content: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, flags=re.S | re.I)
    code = blocks[-1] if blocks else content
    if f"def {entry_point}" in code:
        header_imports = "\n".join(
            line for line in prompt.splitlines() if line.startswith(("from ", "import "))
        )
        if header_imports and header_imports.splitlines()[0] not in code:
            return header_imports + "\n\n" + code
        return code
    return prompt + "\n" + code


def grade_humaneval(code: str, test_code: str, entry_point: str) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=6)
        if proc.returncode == 0:
            return True, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def normalize_num(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else f"{v:.6g}"
    except ValueError:
        return s


def extract_gsm8k_answer(content: str) -> str:
    m = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", content)
    if m:
        return normalize_num(m[-1])
    m = re.findall(r"\\boxed\{([^{}]+)\}", content)
    if m:
        return normalize_num(m[-1])
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", content)
    return normalize_num(nums[-1]) if nums else ""


def summarize_records(records: list[dict]) -> dict:
    tot_tok = sum(r["completion_tokens"] for r in records)
    tot_wall = sum(r["wall_s"] for r in records)
    tot_decode_s = sum(r.get("decode_s", r["wall_s"]) for r in records)
    mean_tps = sum(r["decode_tps"] for r in records) / max(1, len(records))
    mtps = [r["mtp"] for r in records if r.get("mtp")]
    tot_cyc = sum(m["cycles"] for m in mtps)
    tot_mtp_tok = sum(m["tokens"] for m in mtps)
    tot_bb = sum(m["backbone_ms"] for m in mtps)
    sources: dict[str, int] = defaultdict(int)
    for r in records:
        sources[str(r.get("timing_source", "unknown"))] += 1
    return {
        "count": len(records),
        "mtp_matched_count": len(mtps),
        "total_tokens": tot_tok,
        "total_wall_s": round(tot_wall, 2),
        "total_decode_s": round(tot_decode_s, 2),
        "mean_decode_tps": round(mean_tps, 2),
        "decode_weighted_tps": round(tot_tok / max(0.001, tot_decode_s), 2),
        "wall_tps": round(tot_tok / max(0.001, tot_wall), 2),
        "backbone_weighted_tps": round(tot_mtp_tok / (tot_bb / 1000.0), 2) if tot_bb > 0 else 0.0,
        "tau_tok_per_cyc": round(tot_mtp_tok / max(1, tot_cyc), 2) if tot_cyc else 0.0,
        "ms_per_cyc": round(tot_bb / max(1, tot_cyc), 2) if tot_cyc else 0.0,
        "timing_sources": dict(sources),
    }


def run_humaneval(n: int = 20) -> dict:
    ds = load_dataset("openai/openai_humaneval", split="test")
    records, passed = [], 0
    print(f"\n--- HumanEval ({n} problems, temp=0.0) ---", flush=True)
    for i in range(n):
        row = ds[i]
        prompt = (
            "Complete the following Python function. Return ONLY the complete Python code "
            "inside a ```python code block, including any necessary imports.\n\n"
            + row["prompt"]
        )
        r = call_chat([{"role": "user", "content": prompt}], temp=0.0, max_tokens=1536)
        ok, status = grade_humaneval(
            extract_python_code(r["content"], row["prompt"], row["entry_point"]),
            row["test"],
            row["entry_point"],
        )
        passed += int(ok)
        r.update({"task_id": row["task_id"], "passed": ok, "status": status})
        records.append(r)
        m = r["mtp"] or {}
        print(
            f"  [{i+1:02d}/{n}] {row['task_id']:12s} | {'PASS' if ok else 'FAIL':4s} | "
            f"{r['decode_tps']:5.1f} t/s | tau={m.get('tok_per_cyc', 0):4.2f} | "
            f"{m.get('ms_per_cyc', 0):5.1f} ms/c | tok={r['completion_tokens']:4d}",
            flush=True,
        )
    summary = summarize_records(records)
    summary["passed"] = passed
    summary["pass_at_1"] = round(100.0 * passed / n, 1)
    return {"summary": summary, "records": records}


def run_gsm8k(n: int = 20) -> dict:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    records, correct = [], 0
    print(f"\n--- GSM8K ({n} problems, temp=0.0) ---", flush=True)
    for i in range(n):
        row = ds[i]
        gold = normalize_num(row["answer"].split("####")[-1])
        prompt = (
            row["question"]
            + "\nSolve concisely, and write the final numeric answer on the last line in the format: #### <number>"
        )
        r = call_chat([{"role": "user", "content": prompt}], temp=0.0, max_tokens=1536)
        pred = extract_gsm8k_answer(r["content"])
        ok = pred == gold
        correct += int(ok)
        r.update({"idx": i, "gold": gold, "pred": pred, "correct": ok})
        records.append(r)
        m = r["mtp"] or {}
        print(
            f"  [{i+1:02d}/{n}] GSM8K/{i:<4d}   | {'OK  ' if ok else 'MISS':4s} | "
            f"{r['decode_tps']:5.1f} t/s | tau={m.get('tok_per_cyc', 0):4.2f} | "
            f"{m.get('ms_per_cyc', 0):5.1f} ms/c | tok={r['completion_tokens']:4d}",
            flush=True,
        )
    summary = summarize_records(records)
    summary["correct"] = correct
    summary["accuracy"] = round(100.0 * correct / n, 1)
    return {"summary": summary, "records": records}


def run_mt_bench(per_cat: int = 2) -> dict:
    q_path = ensure_mt_bench_questions()
    all_qs = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    by_cat = defaultdict(list)
    for q in all_qs:
        by_cat[q["category"]].append(q)
    selected = [q for cat in sorted(by_cat) for q in by_cat[cat][:per_cat]]
    records, cat_records = [], defaultdict(list)
    print(f"\n--- MT-Bench ({len(selected)} questions, 8 categories) ---", flush=True)
    for idx, q in enumerate(selected):
        cat, temp = q["category"], MT_TEMPS[q["category"]]
        r1 = call_chat([{"role": "user", "content": q["turns"][0]}], temp=temp, max_tokens=512)
        r1.update({"question_id": q["question_id"], "category": cat, "turn": 1, "temp": temp})
        records.append(r1)
        cat_records[cat].append(r1)
        if q == by_cat[cat][0] and len(q["turns"]) > 1:
            reply = r1["content"] or r1["reasoning"][-400:]
            msgs2 = [
                {"role": "user", "content": q["turns"][0]},
                {"role": "assistant", "content": reply},
                {"role": "user", "content": q["turns"][1]},
            ]
            r2 = call_chat(msgs2, temp=temp, max_tokens=512)
            r2.update({"question_id": q["question_id"], "category": cat, "turn": 2, "temp": temp})
            records.append(r2)
            cat_records[cat].append(r2)
    return {
        "summary": summarize_records(records),
        "per_category": {cat: summarize_records(recs) for cat, recs in sorted(cat_records.items())},
        "records": records,
    }


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    n_he = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    n_gsm = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    call_chat([{"role": "user", "content": "Reply OK."}], temp=0.0, max_tokens=16)
    call_chat([{"role": "user", "content": "Reply OK."}], temp=0.7, max_tokens=16)
    out = json.loads(pathlib.Path(OUT_PATH).read_text()) if os.path.exists(OUT_PATH) else {}
    out[label] = {
        "humaneval": run_humaneval(n_he),
        "gsm8k": run_gsm8k(n_gsm),
        "mt_bench": run_mt_bench(per_cat=2),
    }
    pathlib.Path(OUT_PATH).write_text(json.dumps(out, indent=2))
    print(f"\nSaved '{label}' results to {OUT_PATH}")


if __name__ == "__main__":
    main()

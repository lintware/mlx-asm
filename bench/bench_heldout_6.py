#!/usr/bin/env python3
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8089/v1/chat/completions"

def make_prompt(target_words, topic):
    base = f"Topic: {topic}. Write a detailed, step-by-step technical analysis covering architecture, edge cases, formal invariants, and verification. "
    out = []
    i = 0
    while len(" ".join(out).split()) < target_words:
        out.append(f"[{i}] {base}")
        i += 1
    return " ".join(out)

CASES = [
    ("b1_math_proof", [make_prompt(80, "Prove that there are infinitely many primes congruent to 3 mod 4")], 128),
    ("b2_json_sql", [
        make_prompt(100, "Design a normalized PostgreSQL schema for multi-tenant billing"),
        make_prompt(100, "Write a strict JSON Schema for an API rate-limiter config"),
    ], 128),
    ("b3_extreme_ragged", [
        make_prompt(30, "Summarize quicksort."),
        make_prompt(120, "Explain B+ tree concurrency control with crabbing."),
        make_prompt(750, "Analyze Metal 3 simdgroup matrix multiplication tiling, bank conflicts, and register pressure on Apple M3 Ultra"),
    ], 128),
    ("b6_multidomain", [
        make_prompt(80, f"Domain {i}: explain key principles and give a concrete example")
        for i in range(6)
    ], 128),
    ("b8_max_batch", [
        make_prompt(70, f"Task {i}: write a concise technical specification and checklist")
        for i in range(8)
    ], 128),
    ("b3_real_long_1k", [
        make_prompt(780, f"Long technical specification {i}: distributed consensus, Raft log compaction, and snapshot transfer")
        for i in range(3)
    ], 128),
]

def run_one(prompt, max_tokens):
    body = json.dumps({
        "model": "nemochonk",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_tok_t = None
    toks = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or delta.get("reasoning_content") or ""
                if content:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    toks += 1
    t1 = time.perf_counter()
    return t0, first_tok_t or t1, t1, toks

if __name__ == "__main__":
    run_one("Say ok.", 8)
    print(f"{'Case':<20} {'B':>2} {'Gen':>5} {'Prefill_ms':>10} {'Strict_tok_s':>12} {'Raw_tok_s':>10}")
    for name, prompts, max_tok in CASES:
        B = len(prompts)
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            futs = [ex.submit(run_one, p, max_tok) for p in prompts]
            res = [f.result() for f in futs]
        t_end = time.perf_counter()
        prefill_end = max(r[1] for r in res)
        prefill_ms = (prefill_end - t_start) * 1000.0
        decode_s = max(1e-6, t_end - prefill_end)
        total_gen = sum(r[3] for r in res)
        strict_tps = max(0, total_gen - B) / decode_s
        raw_tps = total_gen / decode_s
        print(f"{name:<20} {B:>2} {total_gen:>5} {prefill_ms:>10.1f} {strict_tps:>12.1f} {raw_tps:>10.1f}", flush=True)

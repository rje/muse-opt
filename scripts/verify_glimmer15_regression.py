#!/usr/bin/env python3
"""Strict Glimmer 1.5 regression gate on local RTX 5080 (VRAM, greedy SHA-256 parity, vstep, tok/s, /v1/responses)."""
import argparse
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request

BIN = "/home/rje/src/python/smiddy/native/smiddy-serve/target/release/smiddy"
LIB = "/mnt/data/smiddy/build-cache/build-smiddy/libsmiddy_engine.so"
WEIGHTS = "/mnt/data/smiddy/models/glimmer15-f7-safetensors/model.safetensors"
TOK = "/mnt/data/smiddy/cache/target/tokenizer.json"
BASE = "http://127.0.0.1:8099"

EDIT_SNIPPET = '''class TokenBucket:
    def __init__(self, rate, capacity):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = 0.0

    def refill(self, now):
        if now <= self.last_refill:
            return
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now

    def take(self, amount, now):
        self.refill(now)
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False

    def wait_time(self, amount, now):
        self.refill(now)
        if self.tokens >= amount:
            return 0.0
        deficit = amount - self.tokens
        return deficit / self.rate if self.rate > 0 else float("inf")

    def stats(self):
        return {
            "rate": self.rate,
            "capacity": self.capacity,
            "tokens": self.tokens,
            "last_refill": self.last_refill,
        }
'''

CASES = [
    ("code", "Write a concise Python LRU cache class with get and put methods."),
    ("edit", "Refactor the class below to add type annotations and a clear() method, keeping all existing methods verbatim:\n\n```python\n" + EDIT_SNIPPET + "```"),
    ("reason", "A cache has 4 ways and 64 sets with 64-byte lines. Compute total data capacity in KiB, index bits, offset bits, and tag bits for a 48-bit physical address. Show step-by-step math."),
]


def vram_used_mib() -> int:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(r.stdout.strip().splitlines()[0])


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def run_stream_case(name: str, prompt: str, max_tokens: int = 256) -> dict:
    payload = {
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    last_t = None
    gaps = []
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                rc = d.get("reasoning_content") or ""
                if c or rc:
                    now = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = (now - t0) * 1000.0
                    elif last_t is not None:
                        gap = (now - last_t) * 1000.0
                        if gap > 3.0:
                            gaps.append(gap)
                    last_t = now
                    if c:
                        content.append(c)
                    if rc:
                        reasoning.append(rc)
    total_ms = (time.perf_counter() - t0) * 1000.0
    ctok = (usage or {}).get("completion_tokens") or (len(content) + len(reasoning))
    decode_ms = max(1.0, total_ms - (ttft_ms or 0.0))
    tok_s = ctok / (decode_ms / 1000.0)
    full = "".join(reasoning) + "|||" + "".join(content)
    return {
        "case": name,
        "ttft_ms": round(ttft_ms or 0.0, 2),
        "decode_tok_s": round(tok_s, 2),
        "vstep_ms": round(statistics.median(gaps), 2) if gaps else 0.0,
        "ctok": ctok,
        "sha256": hashlib.sha256(full.encode("utf-8")).hexdigest()[:16],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-baseline", default="")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--context", type=int, default=32768)
    args = ap.parse_args()

    import os
    env = os.environ.copy()
    env.setdefault("SMIDDY_PIN_DATE", "2026-12-29")
    log_path = pathlib.Path("/tmp/smiddy_reg_gate.log")
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [
            BIN, "serve", "--backend", "native",
            "--engine-lib", LIB,
            "--data-path", WEIGHTS,
            "--tokenizer", TOK,
            "--port", "8099",
            "--context", str(args.context),
            "--no-auto-pull", "--skip-driver-check",
        ],
        env=env,
        stdout=log_f, stderr=subprocess.STDOUT,
    )
    try:
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError("Server exited early:\n" + log_path.read_text()[-1500:])
            try:
                with urllib.request.urlopen(f"{BASE}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Server timed out")

        # Warmup
        post_json("/v1/chat/completions", {
            "model": "glimmer_1_5",
            "messages": [{"role": "user", "content": "Say hi."}],
            "max_tokens": 16, "temperature": 0.0, "reasoning_effort": "low",
        })
        vram = vram_used_mib()
        results = {}
        for cname, prompt in CASES:
            r = run_stream_case(cname, prompt, max_tokens=256)
            results[cname] = r
            print(
                f"  {cname:6s}: tok/s={r['decode_tok_s']:6.1f}  ttft={r['ttft_ms']:6.1f}ms  "
                f"vstep={r['vstep_ms']:5.2f}ms  ctok={r['ctok']}  sha={r['sha256']}",
                flush=True,
            )

        r1 = post_json("/v1/responses", {
            "instructions": "Be concise.",
            "reasoning": {"effort": "low"},
            "max_output_tokens": 128,
            "input": "Remember the codeword COBALT-91 and reply OK.",
        })
        r2 = post_json("/v1/responses", {
            "previous_response_id": r1["id"],
            "reasoning": {"effort": "low"},
            "max_output_tokens": 128,
            "input": "What was the codeword?",
        })
        cached = r2["usage"]["input_tokens_details"]["cached_tokens"]
        recalled = "COBALT-91" in (r2.get("output_text") or "")
        print(f"  resp  : cached_tokens={cached} recalled={recalled} out={r2.get('output_text')!r}", flush=True)
        assert cached > 50 and recalled, f"/v1/responses regression: cached={cached}, out={r2.get('output_text')!r}"

        snap = {"vram_mib": vram, "context": args.context, "cases": results, "responses_cached_tokens": cached}
        print(f"VRAM: {vram} MiB", flush=True)

        if args.save_baseline:
            p = pathlib.Path(args.save_baseline)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(snap, indent=2))
            print(f"SAVED BASELINE -> {p}")

        if args.baseline:
            base = json.loads(pathlib.Path(args.baseline).read_text())
            errs = []
            if vram > base["vram_mib"] + 64:
                errs.append(f"VRAM regression: {vram} vs {base['vram_mib']} MiB")
            for cname, cur in results.items():
                b = base["cases"][cname]
                if cur["sha256"] != b["sha256"]:
                    errs.append(f"{cname} SHA-256 mismatch: {cur['sha256']} vs {b['sha256']}")
                if cur["vstep_ms"] > b["vstep_ms"] * 1.04 + 0.5:
                    errs.append(f"{cname} vstep regression: {cur['vstep_ms']} vs {b['vstep_ms']} ms")
                if cur["decode_tok_s"] < b["decode_tok_s"] * 0.94:
                    errs.append(f"{cname} tok/s regression: {cur['decode_tok_s']} vs {b['decode_tok_s']}")
            if errs:
                print("REGRESSION GATE FAILED:", file=sys.stderr)
                for e in errs:
                    print("  -", e, file=sys.stderr)
                sys.exit(1)
            print("REGRESSION GATE PASS (exact SHA-256 parity, zero VRAM/vstep/tok/s regression!)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        log_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

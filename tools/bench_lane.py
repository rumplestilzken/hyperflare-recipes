#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Measure a running lane: TTFT, prefill rate, and decode rate.

The numbers that matter for a long-context lane are the wait before the first
token and the rate after it. A repeat request measures the prefix cache instead
of the engine, so every prompt here is unique: a random nonce plus random
filler words are generated per measurement, and the exact prompt occupancy is
read back from `/v1/messages/count_tokens` rather than estimated.

Modes
-----
    ladder        1k -> --to tokens, streaming, one request per rung
    single        one rung, --prompt-tokens
    concurrency   N simultaneous requests, reporting aggregate and per-request
    needle        ladder plus a buried retrieval check at each rung

Examples
--------
    tools/bench_lane.py --base-url http://spark1:8000 --mode ladder --to 65536
    tools/bench_lane.py --base-url http://spark1:8000 --mode single --prompt-tokens 1048576
    tools/bench_lane.py --base-url http://spark1:8000 --mode concurrency -n 8 --prompt-tokens 4096
    tools/bench_lane.py --base-url http://spark1:8000 --mode needle --to 262144

Writes a JSON record to --out and prints a table. Non-2xx responses, a missing
first token, or an unparsable stream exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import string
import sys
import threading
import time
import urllib.error
import urllib.request

WORDS = (
    "anchor basalt cipher delta ember fathom girder hollow ingot jetty kestrel lantern "
    "marrow nimbus oriel pylon quarry rafter sable tundra umbra vellum wicker xenon yarn "
    "zephyr alder bracken cinder dolmen escarp furrow granite hemlock isthmus juniper "
    "klin lodge mortar nutmeg ochre plinth quill rubble sorrel trellis usher vane whet"
).split()

NEEDLE = "KESTREL-{}-LANTERN"
# The DeepSeek tokenizer splits a word from its digits, so `word1234` is ~3.75
# tokens. Measured on this fleet; the exact occupancy is re-read with
# count_tokens anyway and `measure` rescales once if the estimate is off.
TOKENS_PER_WORD = 3.75


def build_prompt(tokens: int, rng: random.Random, needle: str | None) -> str:
    """Unique filler prose sized by word count at the measured token ratio."""
    nonce = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(12))
    words = [f"{rng.choice(WORDS)}{rng.randint(0, 9999)}"
             for _ in range(max(1, int(tokens / TOKENS_PER_WORD)))]
    if needle:
        at = int(len(words) * 0.62)
        words[at:at] = needle.split()
    words.insert(0, f"RUN-{nonce}")
    body = " ".join(words)
    return (f"{body}\n\nThe passphrase buried in the text above has the form "
            f"WORD-######-WORD. Reply with the exact passphrase and nothing else.")


def count_tokens(base: str, text: str, timeout: float, model: str) -> int | None:
    payload = json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(
        f"{base}/v1/messages/count_tokens", data=payload,
        headers={"content-type": "application/json", "anthropic-version": "2023-06-01"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
    except (urllib.error.URLError, ValueError, TimeoutError):
        return None
    for key in ("input_tokens", "tokens", "count"):
        if isinstance(body.get(key), int):
            return body[key]
    return None


def stream_once(base: str, prompt: str, max_tokens: int, timeout: float, model: str,
                api: str = "completions") -> dict:
    """One streaming request. Returns timings and the generated text.

    api="chat" posts to /v1/chat/completions (the flare lane serves chat and
    messages only; raw completions stop at once) and keeps reasoning separate
    from the answer so the needle check reads the answer.
    """
    if api == "chat":
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }).encode()
        url = f"{base}/v1/chat/completions"
    else:
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }).encode()
        url = f"{base}/v1/completions"
    req = urllib.request.Request(
        url, data=payload,
        headers={"content-type": "application/json", "accept": "text/event-stream"},
        method="POST")
    started = time.perf_counter()
    first = None
    chunks = 0
    text = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or ():
                delta = choice.get("delta") or {}
                if api == "chat":
                    piece = delta.get("content") or ""
                    think = delta.get("reasoning_content") or ""
                else:
                    piece = choice.get("text") or delta.get("content") or ""
                    think = ""
                if think:
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    reasoning.append(think)
                if not piece:
                    continue
                if first is None:
                    first = time.perf_counter()
                chunks += 1
                text.append(piece)
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("stream produced no token")
    decode_tokens = usage.get("completion_tokens") if usage else chunks
    return {
        "ttft_s": first - started,
        "decode_s": end - first,
        "decode_tokens": decode_tokens,
        "total_s": end - started,
        "text": "".join(text),
        "reasoning": "".join(reasoning),
    }


def measure(base: str, tokens: int, args, rng) -> dict:
    needle = NEEDLE.format(rng.randint(100000, 999999)) if args.mode == "needle" else None
    prompt = build_prompt(tokens, rng, needle)
    prompt_tokens = count_tokens(base, prompt, args.timeout, args.model)
    if prompt_tokens is None and args.require_count:
        raise RuntimeError("count_tokens unavailable; pass --no-require-count to estimate")
    if prompt_tokens is not None and abs(prompt_tokens - tokens) > 0.05 * tokens:
        # One rescale rung: the word estimate is a fleet average, not this text's.
        prompt = build_prompt(int(tokens * tokens / prompt_tokens), rng, needle)
        prompt_tokens = count_tokens(base, prompt, args.timeout, args.model)
        if prompt_tokens is None and args.require_count:
            raise RuntimeError("count_tokens unavailable on rescale; pass --no-require-count to estimate")
    exact = prompt_tokens is not None
    prompt_tokens = prompt_tokens or int(len(prompt) / args.chars_per_token)
    row = {"target_tokens": tokens, "prompt_tokens": prompt_tokens, "exact_tokens": exact}
    try:
        run = stream_once(base, prompt, args.max_tokens, args.timeout, args.model, args.api)
    except Exception as error:  # noqa: BLE001 - reported per rung
        row.update(error=str(error))
        return row
    row.update(run)
    row["prefill_tps"] = prompt_tokens / max(run["ttft_s"] - args.overhead_s, 1e-6)
    row["decode_tps"] = run["decode_tokens"] / max(run["decode_s"], 1e-6)
    if needle:
        row["needle"] = needle
        row["needle_found"] = needle in run["text"]
        if run.get("reasoning"):
            row["needle_in_reasoning"] = needle in run["reasoning"]
    return row


def measure_concurrent(base: str, tokens: int, count: int, args, rng) -> dict:
    rows: list[dict] = []
    lock = threading.Lock()
    barrier = threading.Barrier(count)

    def worker(index: int) -> None:
        local = random.Random(rng.random())
        needle = NEEDLE.format(local.randint(100000, 999999)) if args.mode == "needle" else None
        prompt = build_prompt(tokens, local, needle)
        prompt_tokens = count_tokens(base, prompt, args.timeout, args.model) or int(len(prompt) / args.chars_per_token)
        barrier.wait()
        try:
            run = stream_once(base, prompt, args.max_tokens, args.timeout, args.model, args.api)
        except Exception as error:  # noqa: BLE001
            with lock:
                rows.append({"index": index, "prompt_tokens": prompt_tokens, "error": str(error)})
            return
        with lock:
            rows.append({"index": index, "prompt_tokens": prompt_tokens, **run,
                         "ttft_s": run["ttft_s"], "decode_tps": run["decode_tokens"] / max(run["decode_s"], 1e-6)})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    ok = [row for row in rows if "error" not in row]
    return {
        "mode": "concurrency",
        "count": count,
        "wall_s": wall,
        "prompt_tokens": tokens,
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "aggregate_tps": sum(row["decode_tokens"] for row in ok) / max(wall, 1e-6),
        "ttft_median_s": statistics.median([row["ttft_s"] for row in ok]) if ok else None,
        "ttft_max_s": max((row["ttft_s"] for row in ok), default=None),
        "decode_tps_median": statistics.median([row["decode_tps"] for row in ok]) if ok else None,
        "requests": rows,
    }


def print_ladder(rows: list[dict], mode: str) -> None:
    head = f"{'tokens':>10} {'ttft_ms':>9} {'prefill_t/s':>12} {'decode_t/s':>11} {'out':>5}"
    if mode == "needle":
        head += "  needle"
    print(head)
    for row in rows:
        if "error" in row:
            print(f"{row['prompt_tokens']:>10} {'':>9} {'':>12} {'':>11} {'':>5}  ERROR {row['error']}")
            continue
        line = (f"{row['prompt_tokens']:>10} {row['ttft_s'] * 1000:>9.0f} "
                f"{row['prefill_tps']:>12.0f} {row['decode_tps']:>11.2f} {row['decode_tokens']:>5}")
        if mode == "needle":
            if row.get("needle_found"):
                mark = "PASS"
            elif row.get("needle_in_reasoning"):
                mark = "REASON"
            else:
                mark = "MISS"
            line += f"  {mark}"
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash",
                        help="served model name sent in requests")
    parser.add_argument("--mode", choices=("ladder", "single", "concurrency", "needle"), default="ladder")
    parser.add_argument("--api", choices=("completions", "chat"), default="completions",
                        help="completions: /v1/completions (sglang); chat: /v1/chat/completions (flare)")
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--from", dest="start", type=int, default=1024)
    parser.add_argument("--to", type=int, default=16384)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("-n", "--count", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--overhead-s", type=float, default=0.183,
                        help="fixed per-request overhead subtracted from TTFT (0.183 s measured on this fleet)")
    parser.add_argument("--chars-per-token", type=float, default=4.089,
                        help="fallback only; measured 4.089 for markdown-heavy corpora")
    parser.add_argument("--require-count", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    base = args.base_url.rstrip("/")
    rng = random.Random(args.seed)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    try:
        with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
            health = resp.status
    except Exception as error:  # noqa: BLE001
        print(f"lane not healthy at {base}: {error}", file=sys.stderr)
        return 2
    if health != 200:
        print(f"lane unhealthy: HTTP {health}", file=sys.stderr)
        return 2

    if args.mode == "concurrency":
        result = measure_concurrent(base, args.prompt_tokens, args.count, args, rng)
    else:
        if args.mode == "single":
            rungs = [args.prompt_tokens]
        else:
            if args.steps < 2:
                parser.error("--steps needs at least 2")
            ratio = (args.to / args.start) ** (1 / (args.steps - 1))
            rungs = sorted({int(args.start * ratio ** i) for i in range(args.steps)})
        rows = [measure(base, tokens, args, rng) for tokens in rungs]
        result = {"mode": args.mode, "requests": rows}
        print_ladder(rows, args.mode)

    result.update(started=started, base_url=base, argv=sys.argv[1:], host=base)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"\nwrote {args.out}")

    if args.mode == "concurrency":
        print(f"\n{result['ok']}/{result['count']} ok  wall {result['wall_s']:.1f}s  "
              f"aggregate {result['aggregate_tps']:.1f} t/s  ttft median {result['ttft_median_s']:.2f}s")
        return 0 if result["failed"] == 0 else 1

    failures = [row for row in result["requests"] if "error" in row]
    misses = [row for row in result["requests"] if row.get("needle_found") is False]
    if failures:
        print(f"\n{len(failures)} rung(s) failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
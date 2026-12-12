#!/usr/bin/env python3
"""Staged needle rungs past 262k on the hyperflare lane (10.0.0.133:8000).

Every 512k single-shot attempt on 12-05 reset spark1 57-64 s into the prefill,
~240-265k tokens deep, with the 1 Hz ACPI read at 89-91 C -- a few degrees under
the 93-95 C firmware throttle band (GPU T.Limit ~95 C). This feeds the same rungs
(needle at depth 0.5, unique haystack per rung) in short bursts instead: stage k
resends the document up to cut k with max_tokens=1; the server's prefix cache
holds what is already prefilled, so the server prefills only the new lines and
spark1 cools between bursts. The final request adds the question: needle hit,
tail TTFT and tg at full depth.

The first stage that crosses --boundary (262,144) is small (~24k tokens) and
starts cool. Surviving it means the single-shot resets were heat; dying in it
means they were not.

Guards per request (hf-guard's 8 GiB / 95 C x3 / kernel trips stay the last line):
  telemetry  any node >= --abort-temp, spark1 <= --abort-avail-gib, spark1
             samples stale for --stale-s (needle_ladder.Telemetry)
  cache      /metrics prefill_tokens_total polled 1 Hz: a request that prefills
             more than its new tokens x1.25 + 8k is cut
  time       no first token within min(--budget-cap, 15 + 2.5 x expected) s is cut;
             the cap keeps even a full cache miss under ~220k positions
  plan       a stage larger than the plan allows is refused before sending
  stop       after a stage peaks at --stop-temp; halve the step after --shrink-temp
pp per stage = server-counted prefilled tokens / stage wall time (the wall time
includes tokenizing the whole resent prefix, so deep-stage pp reads low).
spark1 nvidia-smi (temp, T.Limit margin, power, SM clock, throttle reasons) is
streamed at 2 Hz to <out>/spark1-nvsmi.csv on orch, so it survives a reset.
"""
import argparse, bisect, http.client, json, os, random, signal, string, subprocess, sys, threading, time
from datetime import datetime, timezone
from urllib.parse import urlparse
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import needle_ladder as nl  # Telemetry, Handle, make_haystack, metrics, wait_gate, utc12, last_sample

QUESTION = ("\n\nQuestion: First line: the secret passkey, exactly as written. "
            "Then two short sentences about where in the document it appeared.")
HEAD = "nick@10.0.0.133"
CACHE_SLACK = 2048  # cached may fall short of the previous prompt by template tokens + page rounding
NVSMI_Q = ("timestamp,temperature.gpu,temperature.gpu.tlimit,power.draw,clocks.sm,"
           "clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,"
           "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,"
           "clocks_event_reasons.hw_power_brake_slowdown")


def iso():
    return datetime.now(timezone.utc).isoformat()


class Doc:
    """One rung's document: haystack lines, needle at depth, cut only at line ends."""

    def __init__(self, target, tpw, depth, seed):
        rng = random.Random(seed ^ 0x5EED)
        self.passkey = "ZQ7-" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
        hay, _ = nl.make_haystack(max(200, int(target / tpw)), seed)
        self.lines = hay.split("\n")
        self.needle_line = int(len(self.lines) * depth)
        self.lines.insert(self.needle_line, f"IMPORTANT RECORD: The secret passkey is {self.passkey}.")
        self.cum = [0]
        for ln in self.lines:
            self.cum.append(self.cum[-1] + len(ln.split()))
        self.tpw = tpw

    @property
    def n(self):
        return len(self.lines)

    def est(self, i):
        return self.cum[i] * self.tpw

    def line_for(self, tokens):
        return min(self.n, bisect.bisect_left(self.cum, tokens / self.tpw))

    def prefix(self, i):
        # ends on "\n" so the tokens are an exact prefix of the full document's
        return "\n".join(self.lines[:i]) + "\n"

    def full(self):
        return "\n".join(self.lines) + QUESTION


def count_prompt(base, model, text):
    """Server-side token count for the full prompt, used to stay under the pack ceiling."""
    try:
        response = requests.post(base + "/v1/messages/count_tokens",
                                 json={"model": model, "messages": [{"role": "user", "content": text}]},
                                 headers={"anthropic-version": "2023-06-01"}, timeout=900)
        response.raise_for_status()
        body = response.json()
    except (requests.RequestException, ValueError) as error:
        print(f"# count_tokens unavailable: {error}", flush=True)
        return None
    for key in ("input_tokens", "tokens", "count"):
        if isinstance(body.get(key), int):
            return body[key]
    return None


class Handle(nl.Handle):
    def __init__(self):
        super().__init__()
        self.first_token = False
        self.done = False


def stream_chat(base, model, content, max_tokens, handle, read_timeout=3600):
    u = urlparse(base)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=read_timeout)
    conn.connect()
    handle.sock = conn.sock
    if handle.aborted:
        handle.abort()
    ttft, parts, usage = None, [], None
    t0 = time.time()
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(500).decode('utf-8', 'replace')}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or d.get("reasoning_content")
                if c:
                    if ttft is None:
                        ttft = time.time() - t0
                        handle.first_token = True
                    parts.append(c)
    except (OSError, http.client.HTTPException) as e:
        if handle.aborted:
            raise RuntimeError("cut by guard") from e
        raise
    finally:
        handle.done = True
        handle.sock = None
        conn.close()
    if handle.aborted:
        raise RuntimeError("cut by guard")
    t_end = time.time()
    if not usage or not usage.get("prompt_tokens"):
        raise RuntimeError("no usage in stream")
    first = ttft if ttft is not None else t_end - t0
    ctok = usage.get("completion_tokens") or len(parts)
    gen_t = max(t_end - t0 - first, 1e-6)
    return {"prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": ctok, "ttft_s": round(first, 2), "wall_s": round(t_end - t0, 2),
            "tg_tok_s": round((ctok - 1) / gen_t, 1) if ctok > 1 and ttft is not None else None,
            "text": "".join(parts)}


class Guard:
    """Cuts one request on a cache miss (server prefills too much) or no first token in time."""

    def __init__(self, base, handle, allowed, budget):
        self.base, self.handle, self.allowed, self.budget = base, handle, allowed, budget
        self.reason, self._stop, self.partial_seen, self.max_seen = None, False, False, 0
        self.p0 = nl.metrics(base)["prefill_tokens_total"]
        self.t0 = time.time()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self._stop:
            el = time.time() - self.t0
            try:
                d = nl.metrics(self.base)["prefill_tokens_total"] - self.p0
                self.max_seen = max(self.max_seen, d)
                if 0 < d and not self.handle.done:
                    self.partial_seen = True
                if d > self.allowed:
                    self.trip(f"cache guard: server prefilled {d:,.0f} > {self.allowed:,.0f} allowed")
                    return
            except Exception:
                pass
            if not self.handle.first_token and not self.handle.done and el > self.budget:
                self.trip(f"time guard: no first token after {el:.0f} s (budget {self.budget:.0f} s)")
                return
            time.sleep(1)

    def trip(self, reason):
        self.reason = reason
        print(f"  !! {nl.utc12()}  ABORT: {reason} -- cutting the request", flush=True)
        self.handle.abort()

    def close(self):
        self._stop = True
        try:
            return nl.metrics(self.base)["prefill_tokens_total"] - self.p0
        except Exception:
            return None


def run_request(base, model, tel, content, max_tokens, allowed, budget):
    """One guarded request. Returns a row; row['error'] set on any cut/failure."""
    handle = Handle()
    row = {"start_utc": iso()}
    tel.tripped = None
    tel.begin(handle)
    tel.poll()  # at least one sample inside every request, however short
    guard = Guard(base, handle, allowed, budget)
    t0 = time.time()
    try:
        row.update(stream_chat(base, model, content, max_tokens, handle))
    except Exception as e:
        row["error"] = tel.tripped or guard.reason or str(e)
    finally:
        prefilled = guard.close()
        tel.poll()
        row["peaks"] = tel.end()
    row["end_utc"] = iso()
    row["elapsed_s"] = round(time.time() - t0, 1)
    row["server_prefilled"] = None if prefilled is None else int(prefilled)
    row["prefill_counter_live"] = guard.partial_seen
    row["allowed"], row["budget_s"] = int(allowed), round(budget, 1)
    return row


def next_target(cur, step, a):
    tol = 2048
    b = a.boundary
    if cur < a.first - tol:
        return a.first
    if cur < b - a.cross_pre - tol:
        return min(cur + step, b - a.cross_pre)
    if cur < b + a.cross_post - tol:
        return b + a.cross_post
    return cur + step


def plan(doc, a, step):
    """Yield (line_index, est_tokens, new_est, crossing) for a dry run at fixed step."""
    cur_i = 0
    out = []
    while cur_i < doc.n:
        tgt = next_target(doc.est(cur_i), step, a)
        i = doc.line_for(tgt)
        if i >= doc.n or doc.est(doc.n) - doc.est(i) < 4096:
            i = doc.n
        out.append((i, doc.est(i), doc.est(i) - doc.est(cur_i), doc.est(cur_i) < a.boundary <= doc.est(i)))
        cur_i = i
    return out


def stage_limit(a, step, crossing, first):
    if first:
        return a.first * 1.1 + 4096
    if crossing:
        return (a.cross_pre + a.cross_post) * 1.25 + 4096
    return step * 1.1 + 4096


def wait_for_lane(base, max_wait, stale_s):
    t0 = time.time()
    ok = 0
    print(f"# {nl.utc12()} waiting up to {max_wait / 60:.0f} min for the lane (3 x /health 200 + fresh spark1 telemetry)",
          flush=True)
    while time.time() - t0 < max_wait:
        try:
            ok = ok + 1 if requests.get(base + "/health", timeout=5).status_code == 200 else 0
        except Exception:
            ok = 0
        if ok >= 3:
            s = nl.last_sample("spark1")
            if s and time.time() - s["ts"] <= stale_s:
                print(f"# {nl.utc12()} lane healthy, spark1 telemetry fresh", flush=True)
                return True
        time.sleep(10)
    return False


def start_nvsmi_log(path):
    f = open(path, "ab", buffering=0)
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=2",
           "-o", "ServerAliveCountMax=3", HEAD,
           f"stdbuf -oL nvidia-smi --query-gpu={NVSMI_Q} --format=csv,noheader -lms 500"]
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://10.0.0.133:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--sizes", default="524288,786432,1000000")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--tpw", type=float, default=1.155)
    ap.add_argument("--first", type=int, default=131072, help="first stage (proven: 262k single shots survive)")
    ap.add_argument("--step", type=int, default=65536)
    ap.add_argument("--boundary", type=int, default=262144)
    ap.add_argument("--cross-pre", type=int, default=16384)
    ap.add_argument("--cross-post", type=int, default=8192)
    ap.add_argument("--max-burst-s", type=float, default=25.0)
    ap.add_argument("--budget-cap", type=float, default=50.0)
    ap.add_argument("--abort-temp", type=int, default=93)
    ap.add_argument("--stop-temp", type=int, default=92)
    ap.add_argument("--shrink-temp", type=int, default=90)
    ap.add_argument("--abort-avail-gib", type=float, default=10.0)
    ap.add_argument("--stale-s", type=float, default=8.0)
    ap.add_argument("--gate-delta", type=int, default=3)
    ap.add_argument("--gate-max-wait", type=int, default=900)
    ap.add_argument("--cooldown-min", type=float, default=40.0)
    ap.add_argument("--cooldown-factor", type=float, default=1.5)
    ap.add_argument("--crossing-cooldown", type=float, default=120.0)
    ap.add_argument("--ceiling", type=int, default=10_485_000,
                    help="rebuild a rung below this counted prompt size (pack ceiling 10,485,760)")
    ap.add_argument("--wait-for-lane", type=float, default=0.0, help="seconds to wait for the lane")
    ap.add_argument("--settle-s", type=float, default=60.0, help="idle settle after the warm-up")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    nonce = random.getrandbits(32)

    if args.plan_only:
        for target in sizes:
            doc = Doc(target, args.tpw, args.depth, (target * 1000003) ^ nonce)
            st = plan(doc, args, args.step)
            print(f"rung {target:,}: {doc.n:,} lines, ~{doc.est(doc.n):,.0f} tokens, needle line {doc.needle_line:,}, "
                  f"{len(st)} stages")
            prev = 0
            for k, (i, est, new, crossing) in enumerate(st, 1):
                lim = stage_limit(args, args.step, crossing, k == 1)
                flag = "  <-- crosses 262,144" if crossing else ""
                bad = "  !! over plan limit" if new > lim else ""
                print(f"  stage {k:>2}: lines {prev:>6,}->{i:>6,}  ~{est - new:>9,.0f} -> {est:>9,.0f}  new ~{new:>7,.0f}{flag}{bad}")
                prev = i
        return

    out_dir = args.out_dir or time.strftime("/home/nick/dev-data/hermes/hyperflare-bench/needle-staged-%Y%m%d-%H%M%SZ",
                                            time.gmtime())
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "results.json")
    doc_json = {"base": args.base, "args": vars(args), "started_utc": iso(), "selftest": None, "rungs": []}

    def save():
        with open(out + ".tmp", "w") as f:
            json.dump(doc_json, f, indent=2)
        os.replace(out + ".tmp", out)

    nv = None

    def finish(code, reason):
        doc_json["stop_reason"] = reason
        doc_json["finished_utc"] = iso()
        save()
        if nv is not None:
            try:
                os.killpg(nv.pid, signal.SIGTERM)
            except OSError:
                pass
        print(f"\n# {nl.utc12()} done; stop_reason={reason}; saved {out}", flush=True)
        summary(doc_json)
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda s, f: finish(143, "SIGTERM"))

    if args.wait_for_lane > 0 and not wait_for_lane(args.base, args.wait_for_lane, args.stale_s):
        finish(4, f"lane not healthy within {args.wait_for_lane:.0f} s")
    model = args.model or requests.get(args.base + "/v1/models", timeout=15).json()["data"][0]["id"]
    doc_json["model"] = model
    nv = start_nvsmi_log(os.path.join(out_dir, "spark1-nvsmi.csv"))

    tel = nl.Telemetry(args)
    tel.start()

    # warm-up: after an `up` the first token can take minutes; tiny prompt, no thermal risk
    print(f"# {nl.utc12()} warm-up request", flush=True)
    w = run_request(args.base, model, tel, "Reply with OK.", 4, 4096, 1500)
    if "error" in w:
        finish(5, f"warm-up failed: {w['error']}")
    time.sleep(args.settle_s)
    now, snap = tel.poll()
    h = snap.get("spark1")
    if not h or now - h["ts"] > args.stale_s:
        finish(4, "no fresh spark1 telemetry")
    gate = min(max(h["tmax_c"] + args.gate_delta, 60), 70)
    doc_json["idle"], doc_json["gate_c"] = snap, gate
    print(f"# model={model} out={out_dir}", flush=True)
    print(f"# idle {nl.utc12()}: " + "  ".join(f"{n} {s['tmax_c']}C/{s['avail_mib'] / 1024:.1f}G"
                                             for n, s in sorted(snap.items())), flush=True)
    print(f"# gate spark1 <= {gate}C; cut at {args.abort_temp}C, spark1 <= {args.abort_avail_gib:g} GiB, "
          f"stale {args.stale_s:g}s; stop after a {args.stop_temp}C stage; halve step after {args.shrink_temp}C",
          flush=True)

    # prefix-cache self-test: 16k then 32k of one document
    t = Doc(32768, args.tpw, 0.5, random.getrandbits(32))
    ia = t.line_for(16384)
    ra = run_request(args.base, model, tel, t.prefix(ia), 1, 16384 * 1.25 + 8192, 40)
    time.sleep(5)
    rb = run_request(args.base, model, tel, t.prefix(t.n), 1, 16384 * 1.25 + 8192, 40) if "error" not in ra else {}
    st = {"a": ra, "b": rb}
    doc_json["selftest"] = st
    save()
    if "error" in ra or "error" in rb:
        finish(6, f"cache self-test request failed: {ra.get('error') or rb.get('error')}")
    need = ra["prompt_tokens"] - CACHE_SLACK
    newb = rb["prompt_tokens"] - ra["prompt_tokens"]
    ok = (rb.get("cached_tokens") or 0) >= need and (rb["server_prefilled"] or 0) <= newb * 1.25 + 8192
    live = ra["prefill_counter_live"] or rb["prefill_counter_live"]
    print(f"# cache self-test: A {ra['prompt_tokens']:,} tok prefilled {ra['server_prefilled']:,} in {ra['wall_s']}s; "
          f"B {rb['prompt_tokens']:,} tok cached {rb.get('cached_tokens')} prefilled {rb['server_prefilled']:,} "
          f"in {rb['wall_s']}s -> {'CARRIES' if ok else 'DOES NOT CARRY'}; prefill counter live mid-request: {live}",
          flush=True)
    if not ok:
        finish(6, "prefix cache does not carry the prefix; staging impossible")
    budget_factor = 2.5 if live else 1.6

    pp_last = 4000.0
    tpw = args.tpw
    last_wall = 0.0
    for target in sizes:
        doc_target = target
        doc = Doc(doc_target, tpw, args.depth, (target * 1000003) ^ nonce)
        if target > 1_000_000 and args.ceiling:
            for _ in range(3):
                counted = count_prompt(args.base, model, doc.full())
                if counted is None or counted <= args.ceiling:
                    break
                doc_target = int(doc_target * args.ceiling / counted)
                print(f"# rung {target:,}: full prompt {counted:,} > ceiling {args.ceiling:,}; "
                      f"rebuilding at ~{doc_target:,}", flush=True)
                doc = Doc(doc_target, tpw, args.depth, (target * 1000003) ^ nonce)
        rung = {"target": target, "passkey": doc.passkey, "lines": doc.n, "needle_line": doc.needle_line,
                "stages": [], "final": None}
        doc_json["rungs"].append(rung)
        print(f"\n## rung {target:,}: {doc.n:,} lines, ~{doc.est(doc.n):,.0f} tokens, needle at line {doc.needle_line:,}",
              flush=True)
        cur_i, prev_prompt, step = 0, 0, args.step
        k = 0
        while cur_i < doc.n:
            k += 1
            step_eff = int(min(step, max(8192, pp_last * args.max_burst_s)))
            tgt = next_target(doc.est(cur_i), step_eff, args)
            i = doc.line_for(tgt)
            if i >= doc.n or doc.est(doc.n) - doc.est(i) < 4096:
                i = doc.n
            new_est = doc.est(i) - doc.est(cur_i)
            crossing = doc.est(cur_i) < args.boundary <= doc.est(i)
            lim = stage_limit(args, step_eff, crossing, k == 1)
            if new_est > lim:
                finish(7, f"plan error: stage {k} new ~{new_est:,.0f} > limit {lim:,.0f}")
            cd = max(args.cooldown_min, args.cooldown_factor * last_wall) if last_wall else 0
            if crossing:
                cd = max(cd, args.crossing_cooldown)
            if cd:
                time.sleep(cd)
            waited, hs = nl.wait_gate(tel, gate, args.gate_max_wait)
            if waited is None:
                finish(8, f"spark1 did not cool to {gate} C within {args.gate_max_wait} s")
            allowed = new_est * 1.25 + 8192
            budget = min(args.budget_cap, 15 + budget_factor * new_est / pp_last)
            print(f"  stage {k:>2} {nl.utc12()}  ~{doc.est(cur_i):>9,.0f} -> ~{doc.est(i):>9,.0f} (new ~{new_est:,.0f})"
                  f"  spark1 {hs['tmax_c']}C  budget {budget:.0f}s" + ("  ** crossing 262,144 **" if crossing else ""),
                  flush=True)
            row = run_request(args.base, model, tel, doc.prefix(i), 1, allowed, budget)
            row.update({"stage": k, "lines": [cur_i, i], "est_tokens": [round(doc.est(cur_i)), round(doc.est(i))],
                        "new_est": round(new_est), "crossing": crossing, "spark1_start_c": hs["tmax_c"]})
            rung["stages"].append(row)
            save()
            pk = row["peaks"].get("spark1", {})
            if "error" in row:
                finish(9, f"rung {target:,} stage {k}: {row['error']}")
            cached = row.get("cached_tokens") or 0
            if prev_prompt and cached < prev_prompt - CACHE_SLACK:
                finish(10, f"rung {target:,} stage {k}: cache held only {cached:,} of {prev_prompt:,}")
            new = row["server_prefilled"] or (row["prompt_tokens"] - cached)
            row["pp_tok_s"] = round(new / row["wall_s"], 1) if row["wall_s"] > 0 else None
            if row["pp_tok_s"]:
                pp_last = row["pp_tok_s"]
            last_wall = row["wall_s"]
            doc.tpw = row["prompt_tokens"] / max(doc.cum[i], 1)
            tpw = doc.tpw
            prev_prompt = row["prompt_tokens"]
            print(f"           prompt {row['prompt_tokens']:,}  cached {cached:,}  prefilled {new:,}  "
                  f"{row['wall_s']}s  pp {row['pp_tok_s']} tok/s  spark1 {hs['tmax_c']}->{pk.get('tmax_peak')}C "
                  f"gpu {pk.get('gpu_c_peak')}C/{pk.get('gpu_w_peak')}W", flush=True)
            if crossing:
                print(f"           crossed 262,144: prefix {row['prompt_tokens']:,} tokens, spark1 answering", flush=True)
            save()
            peak = pk.get("tmax_peak") or 0
            if peak >= args.stop_temp:
                finish(11, f"rung {target:,} stage {k} peaked {peak} C >= {args.stop_temp} C")
            if peak >= args.shrink_temp:
                step = max(8192, step // 2)
                print(f"           peak {peak} C >= {args.shrink_temp} C: step now {step:,}", flush=True)
            cur_i = i

        # final: the question at full depth; only the tail is uncached
        time.sleep(max(args.cooldown_min, args.cooldown_factor * last_wall))
        waited, hs = nl.wait_gate(tel, gate, args.gate_max_wait)
        if waited is None:
            finish(8, f"spark1 did not cool to {gate} C within {args.gate_max_wait} s")
        print(f"  final    {nl.utc12()}  question at ~{doc.est(doc.n):,.0f} tokens  spark1 {hs['tmax_c']}C", flush=True)
        row = run_request(args.base, model, tel, doc.full(), args.max_tokens, doc.n, args.budget_cap)
        row["spark1_start_c"] = hs["tmax_c"]
        rung["final"] = row
        save()
        if "error" in row:
            finish(9, f"rung {target:,} final: {row['error']}")
        row["hit"] = doc.passkey.lower() in row["text"].lower()
        stages = rung["stages"]
        tot_new = sum((s.get("server_prefilled") or 0) for s in stages)
        tot_t = sum(s["wall_s"] for s in stages)
        rung["pp_aggregate"] = round(tot_new / tot_t, 1) if tot_t else None
        rung["pp_deepest_stage"] = stages[-1].get("pp_tok_s")
        pk = row["peaks"].get("spark1", {})
        print(f"  final    prompt {row['prompt_tokens']:,}  cached {row.get('cached_tokens')}  "
              f"hit={row['hit']}  ttft {row['ttft_s']}s  tg {row['tg_tok_s']} tok/s  out {row['completion_tokens']}  "
              f"spark1 peak {pk.get('tmax_peak')}C", flush=True)
        print(f"           answer: {row['text'][:150]!r}", flush=True)
        save()
        last_wall = row["wall_s"]
    finish(0, None)


def summary(d):
    print("\n| Rung | Prompt tok | Needle | Stages | Prefill pp agg tok/s | pp deepest stage | Final TTFT s | TG tok/s "
          "| spark1 peak C |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in d.get("rungs", []):
        f = r.get("final") or {}
        peaks = [s.get("peaks", {}).get("spark1", {}).get("tmax_peak") or 0 for s in r["stages"]]
        peaks.append((f.get("peaks") or {}).get("spark1", {}).get("tmax_peak") or 0)
        if f and "error" not in f and "hit" in f:
            print(f"| {r['target']:,} | {f['prompt_tokens']:,} | {'HIT' if f['hit'] else 'MISS'} | {len(r['stages'])} | "
                  f"{r.get('pp_aggregate')} | {r.get('pp_deepest_stage')} | {f['ttft_s']} | {f['tg_tok_s']} | "
                  f"{max(peaks)} |")
        else:
            last = r["stages"][-1] if r["stages"] else {}
            why = f.get("error") or last.get("error") or "stopped"
            print(f"| {r['target']:,} | - | {why} | {len(r['stages'])} | - | - | - | - | {max(peaks)} |")


if __name__ == "__main__":
    main()

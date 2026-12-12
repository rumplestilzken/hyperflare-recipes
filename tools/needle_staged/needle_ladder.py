#!/usr/bin/env python3
"""Graduated needle-in-a-haystack ladder: prefill (pp) and decode (tg) per rung,
gated and guarded by the lane's own per-node telemetry.

hf-guard writes one fsync'd sample per second on every Spark; hf-monitor mirrors
them to ~/flare-runtime/monitor/sparkN.samples.log on orch. This bench reads those
mirrored tails (no extra load on the nodes) and:
  - holds each rung until spark1 is back within --gate-delta C of its idle at start
  - cuts the in-flight request (socket shutdown) when any node's hottest zone
    reaches --abort-temp, spark1 MemAvailable falls to --abort-avail-gib, or
    spark1's samples go stale for --stale-s
  - starts no further rung once a rung peaked at --stop-temp
  - records per rung: start temp, peak zone / GPU temp, GPU power, min MemAvailable
hf-guard stays the last line (8 GiB / 95 C / kernel trips dive out of the rank).

Rungs above 262,144 tokens are refused without --allow-above-262k: on 12-05
spark1 reset twice, ~10 s into a 512k request that followed this ladder.

--selftest-abort sends one 65k request, cuts it mid-prefill, and reports whether
the server releases it (inflight, KV pages, cancelled counter, prefill tokens).
"""
import argparse, http.client, json, os, random, re, signal, socket, string, sys, threading, time
from datetime import datetime, timezone
from urllib.parse import urlparse
import requests

WORDS = ("the of and to in a is that for it as with on be by this are from at or have "
         "an they which one you were her all she there would their we him been has when who "
         "will more no if out so said what up its about into than them can only other new some "
         "could time these two may then do first any my now such like our over man me even most "
         "made after also did many before must through back years where much your way well down "
         "should because each just those people mr how too little state good very make world still "
         "own see men work long get here between both life being under never day same another know "
         "while last might us great old year off come since against go came right used take three").split()

MON_DIR = "/home/nick/flare-runtime/monitor"
NODES = ("spark1", "spark2", "spark3", "spark4")
SAMPLE_RE = re.compile(r"^(\S+) avail=(\d+)M .*?\btmax=(\d+)C .*?\bgpu=(\S*)")
SAFE_MAX = 262144


def utc12(ts=None):
    d = datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc)
    return d.strftime("%I:%M:%S %p UTC")


def last_sample(node):
    path = os.path.join(MON_DIR, f"{node}.samples.log")
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    lines = data.split("\n")
    if not data.endswith("\n"):
        lines = lines[:-1]  # a line still being written
    for line in reversed(lines):
        m = SAMPLE_RE.match(line)
        if not m:
            continue
        gpu = m.group(4).split(",")

        def num(i):
            try:
                return float(gpu[i])
            except (ValueError, IndexError):
                return None
        try:
            ts = datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
        return {"ts": ts, "avail_mib": int(m.group(2)), "tmax_c": int(m.group(3)),
                "gpu_c": num(0), "gpu_w": num(1)}
    return None


class Handle:
    """Owns the request socket so another thread can cut it at any point,
    including while the server is still prefilling and has sent nothing."""

    def __init__(self):
        self.sock = None
        self.aborted = False

    def abort(self):
        self.aborted = True
        s = self.sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Telemetry:
    def __init__(self, args):
        self.a = args
        self.lock = threading.Lock()
        self.rung = None
        self.handle = None
        self.tripped = None
        self._stop = False

    def poll(self):
        snap = {}
        for n in NODES:
            s = last_sample(n)
            if s:
                snap[n] = s
        with self.lock:
            if self.rung is not None:
                for n, s in snap.items():
                    pk = self.rung.setdefault(n, {"tmax_peak": s["tmax_c"], "gpu_c_peak": s["gpu_c"],
                                                  "gpu_w_peak": s["gpu_w"], "avail_min_mib": s["avail_mib"]})
                    pk["tmax_peak"] = max(pk["tmax_peak"], s["tmax_c"])
                    pk["avail_min_mib"] = min(pk["avail_min_mib"], s["avail_mib"])
                    for k, v in (("gpu_c_peak", s["gpu_c"]), ("gpu_w_peak", s["gpu_w"])):
                        if v is not None:
                            pk[k] = v if pk[k] is None else max(pk[k], v)
        return time.time(), snap

    def danger(self, now, snap):
        a = self.a
        for n, s in snap.items():
            if s["tmax_c"] >= a.abort_temp:
                return f"{n} hottest zone {s['tmax_c']} C >= {a.abort_temp} C"
        h = snap.get("spark1")
        if h is None:
            return "spark1 telemetry unreadable"
        if now - h["ts"] > a.stale_s:
            return f"spark1 telemetry stale for {now - h['ts']:.0f} s"
        if h["avail_mib"] <= a.abort_avail_gib * 1024:
            return f"spark1 MemAvailable {h['avail_mib']} MiB <= {a.abort_avail_gib:g} GiB"
        return None

    def loop(self):
        while not self._stop:
            now, snap = self.poll()
            reason = self.danger(now, snap)
            with self.lock:
                active = self.rung is not None
                h = self.handle
            if reason and active and not self.tripped:
                self.tripped = reason
                print(f"  !! {utc12()}  ABORT: {reason} -- cutting the request", flush=True)
                if h is not None:
                    h.abort()
            time.sleep(1)

    def start(self):
        threading.Thread(target=self.loop, daemon=True).start()

    def begin(self, handle):
        with self.lock:
            self.rung = {}
            self.handle = handle

    def end(self):
        with self.lock:
            r, self.rung, self.handle = self.rung, None, None
        return r or {}


def make_haystack(n_words, seed):
    rng = random.Random(seed)
    out, made, rec = [], 0, 0
    while made < n_words:
        rec += 1
        n = rng.randint(16, 28)
        out.append(f"Record {rec}: " + " ".join(rng.choice(WORDS) for _ in range(n)) + ".")
        made += n + 2
    return "\n".join(out), made


def build_prompt(target_tokens, tokens_per_word, depth, passkey, seed):
    n_words = max(200, int(target_tokens / tokens_per_word))
    hay, made = make_haystack(n_words, seed)
    lines = hay.split("\n")
    lines.insert(int(len(lines) * depth), f"IMPORTANT RECORD: The secret passkey is {passkey}.")
    q = ("\n\nQuestion: First line: the secret passkey, exactly as written. "
         "Then two short sentences about where in the document it appeared.")
    return "\n".join(lines) + q, made


def run_one(base, model, prompt, max_tokens, read_timeout, handle):
    u = urlparse(base)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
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
                    parts.append(c)
    except (OSError, http.client.HTTPException) as e:
        if handle.aborted:
            raise RuntimeError("aborted by guard") from e
        raise
    finally:
        handle.sock = None
        conn.close()
    if handle.aborted:
        raise RuntimeError("aborted by guard")
    t_end = time.time()
    if ttft is None:
        ttft = t_end - t0
    ptok = (usage or {}).get("prompt_tokens")
    ctok = (usage or {}).get("completion_tokens") or len(parts)
    if not ptok:
        raise RuntimeError("no usage in stream; cannot measure pp")
    gen_t = max(t_end - t0 - ttft, 1e-6)
    return {
        "prompt_tokens": ptok,
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 2),
        "wall_s": round(t_end - t0, 2),
        "pp_tok_s": round(ptok / ttft, 1) if ttft > 0 else None,
        "tg_tok_s": round((ctok - 1) / gen_t, 1) if ctok > 1 else None,
        "text": "".join(parts),
    }


def metrics(base):
    vals = {}
    txt = requests.get(base + "/metrics", timeout=5).text
    for line in txt.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        k, v = line.rsplit(" ", 1)
        if k in ("flare_http_inflight_requests", "flare_pending_requests", "flare_free_kv_pages",
                 "flare_total_kv_pages", "flare_requests_cancelled_total", "flare_prefill_tokens_total",
                 "flare_generated_tokens_total"):
            vals[k.replace("flare_", "")] = float(v)
    return vals


def selftest_abort(args, model):
    m0 = metrics(args.base)
    prompt, _ = build_prompt(65536, 1.155, 0.5, "ZQ7-SELFTEST", seed=random.getrandbits(32))
    handle, res = Handle(), {}

    def worker():
        try:
            run_one(args.base, model, prompt, 16, 600, handle)
            res["outcome"] = "completed (abort did NOT cut it)"
        except Exception as e:
            res["outcome"] = f"raised: {e}"
        res["t_return"] = time.time()

    print(f"# selftest {utc12()}: 65k request, cut at +4 s", flush=True)
    th = threading.Thread(target=worker)
    th.start()
    time.sleep(4.0)
    m_mid = metrics(args.base)
    t_abort = time.time()
    handle.abort()
    th.join(60)
    print(f"  client: {res.get('outcome')} {res['t_return'] - t_abort:.2f} s after the cut", flush=True)
    print(f"  at +4 s: inflight={m_mid.get('http_inflight_requests'):.0f} "
          f"free_kv={m_mid.get('free_kv_pages'):.0f}/{m_mid.get('total_kv_pages'):.0f}", flush=True)
    released = None
    for _ in range(60):
        m = metrics(args.base)
        if (m["http_inflight_requests"] == 0 and m["pending_requests"] == 0
                and m["free_kv_pages"] >= m0["free_kv_pages"]):
            released = time.time() - t_abort
            break
        time.sleep(0.5)
    m5 = metrics(args.base)
    time.sleep(10)
    m15 = metrics(args.base)
    print(f"  server released (inflight 0, KV pages back): "
          f"{'%.1f s after the cut' % released if released is not None else 'NOT within 30 s'}", flush=True)
    print(f"  cancelled_total +{m15['requests_cancelled_total'] - m0['requests_cancelled_total']:.0f}; "
          f"prefill_tokens_total +{m5['prefill_tokens_total'] - m0['prefill_tokens_total']:.0f} at release, "
          f"+{m15['prefill_tokens_total'] - m0['prefill_tokens_total']:.0f} 10 s later "
          f"(full prompt would be ~65,500)", flush=True)
    return released is not None


def wait_gate(tel, gate_c, max_wait):
    t0 = time.time()
    while True:
        now, snap = tel.poll()
        h = snap.get("spark1")
        if h and now - h["ts"] <= tel.a.stale_s and h["tmax_c"] <= gate_c \
                and h["avail_mib"] > (tel.a.abort_avail_gib + 2) * 1024:
            return round(time.time() - t0, 1), h
        if time.time() - t0 > max_wait:
            return None, h
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://10.0.0.133:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--sizes", default="4096,8192,16384,32768,65536,131072,262144")
    ap.add_argument("--allow-above-262k", action="store_true")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--read-timeout", type=int, default=3600)
    ap.add_argument("--abort-temp", type=int, default=85)
    ap.add_argument("--stop-temp", type=int, default=80)
    ap.add_argument("--abort-avail-gib", type=float, default=10.0)
    ap.add_argument("--stale-s", type=float, default=8.0)
    ap.add_argument("--gate-delta", type=int, default=3)
    ap.add_argument("--gate-max-wait", type=int, default=900)
    ap.add_argument("--cooldown-min", type=float, default=60.0)
    ap.add_argument("--cooldown-factor", type=float, default=1.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--selftest-abort", action="store_true")
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    if max(sizes) > SAFE_MAX and not args.allow_above_262k:
        sys.exit(f"REFUSING: {max(sizes)} > {SAFE_MAX}; spark1 reset twice on 12-05 at the 512k rung. "
                 "Pass --allow-above-262k only on Nick's explicit go.")

    model = args.model or requests.get(args.base + "/v1/models", timeout=15).json()["data"][0]["id"]

    if args.selftest_abort:
        sys.exit(0 if selftest_abort(args, model) else 1)

    out_dir = args.out_dir or time.strftime("/home/nick/dev-data/hermes/hyperflare-bench/needle-%Y%m%d-%H%M%SZ",
                                            time.gmtime())
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "results.json")

    tel = Telemetry(args)
    now, snap = tel.poll()
    h = snap.get("spark1")
    if not h or now - h["ts"] > args.stale_s:
        sys.exit("REFUSING: no fresh spark1 telemetry from hf-monitor")
    gate = min(max(h["tmax_c"] + args.gate_delta, 60), 70)
    print(f"# model={model} base={args.base} depth={args.depth} out={out}", flush=True)
    print(f"# idle {utc12()}: " + "  ".join(f"{n} {s['tmax_c']}C/{s['avail_mib'] / 1024:.1f}G"
                                         for n, s in sorted(snap.items())), flush=True)
    print(f"# gate spark1 <= {gate}C before each rung; cut at {args.abort_temp}C or spark1 <= "
          f"{args.abort_avail_gib:g} GiB; no new rung after a {args.stop_temp}C peak", flush=True)
    tel.start()

    doc = {"base": args.base, "model": model, "started_utc": datetime.now(timezone.utc).isoformat(),
           "args": vars(args), "idle": snap, "gate_c": gate, "results": []}
    results = doc["results"]

    def save():
        with open(out + ".tmp", "w") as f:
            json.dump(doc, f, indent=2)
        os.replace(out + ".tmp", out)

    def on_term(signum, frame):
        save()
        sys.exit(143)
    signal.signal(signal.SIGTERM, on_term)

    nonce = random.getrandbits(32)
    tpw = 1.155
    stop_reason = None
    for target in sizes:
        if results and results[-1].get("peaks", {}).get("spark1", {}).get("tmax_peak", 0) >= args.stop_temp:
            stop_reason = f"previous rung peaked at {results[-1]['peaks']['spark1']['tmax_peak']} C >= {args.stop_temp} C"
            break
        if results:
            # Die sensors fall back to idle within seconds; board/VRM heat does not, so
            # also hold a time-based cooldown at least as long as the last rung ran.
            cd = max(args.cooldown_min, args.cooldown_factor * results[-1].get("elapsed_s", 0))
            print(f"          cooldown {cd:.0f}s", flush=True)
            time.sleep(cd)
        waited, hs = wait_gate(tel, gate, args.gate_max_wait)
        if waited is None:
            stop_reason = f"spark1 did not cool to {gate} C within {args.gate_max_wait} s"
            break
        passkey = "ZQ7-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        prompt, n_words = build_prompt(target, tpw, args.depth, passkey, seed=(target * 1000003) ^ nonce)
        row = {"target": target, "passkey": passkey, "gate_wait_s": waited,
               "spark1_start_c": hs["tmax_c"], "spark1_start_avail_mib": hs["avail_mib"]}
        print(f"{target:>8}  start {utc12()}  spark1 {hs['tmax_c']}C {hs['avail_mib'] / 1024:.1f}G"
              f"  (gate wait {waited}s)", flush=True)
        handle = Handle()
        tel.begin(handle)
        t0 = time.time()
        row["start_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            m = run_one(args.base, model, prompt, args.max_tokens, args.read_timeout, handle)
            row.update(m)
            row["hit"] = passkey.lower() in m["text"].lower()
            tpw = m["prompt_tokens"] / n_words
        except Exception as e:
            row["error"] = f"GUARD ABORT: {tel.tripped}" if tel.tripped else str(e)
        finally:
            row["peaks"] = tel.end()
        row["end_utc"] = datetime.now(timezone.utc).isoformat()
        row["elapsed_s"] = round(time.time() - t0, 1)
        pk = row["peaks"].get("spark1", {})
        if "error" in row:
            print(f"{target:>8}  STOPPED: {row['error']}", flush=True)
        else:
            print(f"{target:>8}  ptok={row['prompt_tokens']}  hit={row['hit']}  ttft={row['ttft_s']}s  "
                  f"pp={row['pp_tok_s']} tok/s  tg={row['tg_tok_s']} tok/s  out={row['completion_tokens']}  "
                  f"spark1 peak {pk.get('tmax_peak')}C gpu {pk.get('gpu_c_peak')}C/{pk.get('gpu_w_peak')}W "
                  f"min {pk.get('avail_min_mib', 0) / 1024:.1f}G", flush=True)
            print(f"          answer: {row['text'][:150]!r}", flush=True)
        results.append(row)
        save()
        if "error" in row:
            stop_reason = row["error"]
            break
    tel._stop = True
    doc["stop_reason"] = stop_reason
    doc["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(f"\n# {utc12()} done; stop_reason={stop_reason}; saved {out}", flush=True)
    print("\n| Rung | Prompt tok | Needle | TTFT s | PP tok/s | TG tok/s | spark1 start->peak C | GPU W peak | min free GiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        pk = r.get("peaks", {}).get("spark1", {})
        if "error" in r:
            print(f"| {r['target']} | - | {r['error']} | - | - | - | {r['spark1_start_c']}->{pk.get('tmax_peak')} | "
                  f"{pk.get('gpu_w_peak')} | {pk.get('avail_min_mib', 0) / 1024:.1f} |")
        else:
            print(f"| {r['target']} | {r['prompt_tokens']} | {'HIT' if r['hit'] else 'MISS'} | {r['ttft_s']} | "
                  f"{r['pp_tok_s']} | {r['tg_tok_s']} | {r['spark1_start_c']}->{pk.get('tmax_peak')} | "
                  f"{pk.get('gpu_w_peak')} | {pk.get('avail_min_mib', 0) / 1024:.1f} |")


if __name__ == "__main__":
    main()

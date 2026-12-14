#!/usr/bin/env python3
"""One cold request, full ~10.47M document, no warm-up and no staged prefixes.

This is the final single-shot proof for the 10M lane. It deliberately does not
send the tiny warm-up or the prefix-cache self-test that needle_staged.py uses:
the first request after the lane is healthy is the 10M request itself.
"""

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import requests

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)

import needle_ladder as nl  # noqa: E402
from needle_staged import Doc, Guard, Handle, start_nvsmi_log, stream_chat  # noqa: E402

BASE = "http://10.0.0.133:8000"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--target", type=int, default=10_470_000)
    ap.add_argument("--tpw", type=float, default=1.18,
                    help="words-to-tokens estimate used to size the document; 1.18 leaves 10M context headroom")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--allowed", type=int, default=0,
                    help="cache-guard ceiling; 0 = target*1.25 + 8192")
    ap.add_argument("--budget", type=float, default=43_200.0,
                    help="time for the first token; 0 = wait for the socket (12 h for 10M)")
    ap.add_argument("--read-timeout", type=float, default=43_200.0)
    ap.add_argument("--abort-temp", type=int, default=95,
                    help="client telemetry heat cut; hf-guard is also 95 C")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or time.strftime("/home/nick/dev-data/hermes/hyperflare-bench/needle-10m-single-%Y%m%d-%H%M%SZ",
                                        time.gmtime())
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "results.json")

    nonce = random.getrandbits(32)
    doc = Doc(args.target, args.tpw, 0.5, (args.target * 1000003) ^ nonce)
    text = doc.full()
    print(f"# target {args.target:,}  lines {doc.n:,}  est {doc.est(doc.n):,.0f}  "
          f"needle line {doc.needle_line:,}  passkey {doc.passkey}", flush=True)
    print(f"# no warm-up, no self-test, no stages; one request max_tokens={args.max_tokens}", flush=True)

    allowed = args.allowed or int(args.target * 1.25 + 8192)
    model = requests.get(args.base + "/v1/models", timeout=15).json()["data"][0]["id"]
    tel_args = SimpleNamespace(abort_temp=args.abort_temp, abort_avail_gib=8.0, stale_s=8.0,
                               base=args.base)
    tel = nl.Telemetry(tel_args)
    tel.start()
    tel.poll()

    # Wait for a fresh, cool spark1 sample. This is telemetry only; no request.
    waited, hs = nl.wait_gate(tel, 70, 900)
    if waited is None:
        raise SystemExit(f"REFUSING: spark1 did not settle: {hs}")

    handle = Handle()
    tel.begin(handle)
    tel.poll()
    guard = Guard(args.base, handle, allowed, args.budget) if args.budget > 0 else None
    nv = start_nvsmi_log(os.path.join(out_dir, "spark1-nvsmi.csv"))
    row = {"start_utc": nl.utc12(), "target": args.target, "passkey": doc.passkey,
           "lines": doc.n, "est_tokens": round(doc.est(doc.n)), "allowed": allowed,
           "budget_s": args.budget, "read_timeout_s": args.read_timeout,
           "spark1_start_c": hs["tmax_c"] if hs else None, "max_tokens": args.max_tokens}
    t0 = time.time()
    try:
        print(f"# sending {len(text):,} chars at {nl.utc12()} (spark1 {row['spark1_start_c']}C)", flush=True)
        row.update(stream_chat(args.base, model, text, args.max_tokens, handle,
                               read_timeout=args.read_timeout))
    except Exception as e:
        row["error"] = (tel.tripped or (guard.reason if guard else None) or str(e))
    finally:
        if guard:
            row["server_prefilled"] = guard.close()
        tel.poll()
        row["peaks"] = tel.end()
        row["end_utc"] = nl.utc12()
        row["elapsed_s"] = round(time.time() - t0, 1)
        try:
            os.killpg(nv.pid, 15)
        except OSError:
            pass

    with open(out, "w") as f:
        json.dump({"args": vars(args), "row": row}, f, indent=2)
    print(json.dumps(row, indent=2)[:8000], flush=True)
    print(f"# saved {out}", flush=True)
    if "error" in row:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

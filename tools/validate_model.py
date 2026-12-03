#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Report whether a checkpoint is present, and every path probed looking for it.

Read-only: opens no sockets and downloads nothing. Each candidate path is printed
with its state before any verdict, so a miss shows where it looked rather than
only that it failed.

A path is `complete` only when `model.safetensors.index.json` is present and
every shard it names exists non-empty; `partial` means an index exists with
shards missing, which is the normal shape of an interrupted pull.

    validate_model.py --hf-home /home/nick/.cache/huggingface \\
        --repo rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated \\
        --revision 3e7ce9e71142ee821de23c87e72f97f34c374bd8

Exit 0 when a candidate is complete, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def candidates(hf_home: Path, repo: str, revision: str) -> list[tuple[str, Path]]:
    """Every path the loader would try, in the order the resolver tries them."""
    hub = Path(hf_home) / "hub"
    name = f"models--{repo.replace('/', '--')}"
    exact = hub / name / "snapshots" / revision
    found = [("exact snapshot", exact)]
    base = hub / name / "snapshots"
    if base.is_dir():
        for actual in sorted(base.iterdir()):
            if actual.name != revision and actual.name.startswith(revision[:8]):
                found.append(("snapshot, revision prefix", actual))
    if hub.is_dir():
        for entry in sorted(hub.iterdir()):
            if entry.name != name and entry.name.casefold() == name.casefold():
                found.append(("repository, case-folded name", entry / "snapshots" / revision))
    found.append(("repository root (needs an index)", hub / name))
    found.append(("hub root", hub))
    found.append(("hf home", Path(hf_home)))
    return found


def state(path: Path) -> tuple[str, list[str]]:
    """Classify a candidate; returns (state, notes)."""
    if not path.exists():
        return "missing", []
    if path.is_file():
        return ("non-empty" if path.stat().st_size else "empty"), []
    index = path / "model.safetensors.index.json"
    single = path / "model.safetensors"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text()).get("weight_map") or {}
        except ValueError:
            return "index unreadable", []
        missing = sorted({shard for shard in weight_map.values() if not (path / shard).is_file()})
        empty = sorted({shard for shard in weight_map.values()
                        if (path / shard).is_file() and not (path / shard).stat().st_size})
        notes = []
        if missing:
            notes.append(f"{len(missing)} shard(s) missing, first {missing[0]}")
        if empty:
            notes.append(f"{len(empty)} shard(s) empty, first {empty[0]}")
        if missing or empty:
            return "partial", notes
        return "complete", [f"{len(weight_map)} tensor entries, {len(set(weight_map.values()))} shards"]
    if single.is_file():
        return ("single-file, non-empty" if single.stat().st_size else "single-file, empty"), []
    entries = [p for p in path.iterdir()] if os.access(path, os.R_OK) else []
    return ("directory, no index" if entries else "directory, empty"), []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-home", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--where", default="host", help="label for the context being checked")
    args = parser.parse_args(argv)

    probe = candidates(Path(args.hf_home).expanduser(), args.repo, args.revision)
    rows = []
    rank = {"missing": 0, "directory, empty": 1, "directory, no index": 2,
            "root, no index": 2, "partial": 3, "single-file, non-empty": 4, "complete": 5}
    best = "missing"
    for label, path in probe:
        verdict, notes = state(path)
        if label.endswith("root (needs an index)") or label in ("hub root", "hf home"):
            verdict = "root, no index"
        rows.append({"context": args.where, "probe": label, "path": str(path),
                     "state": verdict, "notes": notes})
        # Roots exist on any host, so they inform the report but do not decide it.
        if verdict != "root, no index" and rank.get(verdict, 0) > rank.get(best, 0):
            best = verdict

    if args.json:
        print(json.dumps({"hf_home": args.hf_home, "repo": args.repo,
                          "revision": args.revision, "verdict": best, "probes": rows}, indent=2))
    else:
        print(f"checking {args.repo}@{args.revision[:8]} in the {args.where}")
        print(f"  HF_HOME={args.hf_home}")
        for row in rows:
            note = f"  ({'; '.join(row['notes'])})" if row["notes"] else ""
            print(f"  {row['state']:<28} {row['probe']:<32} {row['path']}{note}")
        print(f"  verdict: {best}")
    return 0 if best in ("complete", "single-file, non-empty") else 1


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Upload an extensionless packed Flare core to Hugging Face in verified parts.

A packed 10M core is larger than the Hub's 500 GB per-file hard limit. This
uploader splits the source into ordered parts (100 GB by default, below the
200 GB recommendation), uploads them through Hugging Face's Xet transport, and
publishes a final manifest containing the whole-file SHA-256 and every part's
size and SHA-256. The manifest is deliberately uploaded last: a repository with
only some parts is visibly incomplete.

The tool is resumable. A completed part is deleted locally after a successful
upload; an interrupted part remains in the work directory and is reused and
verified on the next run. Re-running after an interruption never re-splits or
re-uploads a part that is already present remotely with the same size.

Examples:
    python3 tools/upload_packed_core.py --check
    python3 tools/upload_packed_core.py \\
        --token-file ~/.cache/huggingface/token.write

Exit codes:
    0  all parts and the manifest are present
    1  transport, authentication, or verification failure
    2  source or remote preflight conflict
    3  source is missing or not a regular file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Set this before importing huggingface_hub so the Xet upload path sees it.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import HfApi  # noqa: E402
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError  # noqa: E402
from huggingface_hub.hf_api import RepoFile  # noqa: E402

DEFAULT_REPO = "rumplestilzken/dsv41f-ablit-tp4-10m-b2048"
DEFAULT_SOURCE = "/home/nick/flare-runtime/dsv41f-ablit-tp4-10m-b2048"
DEFAULT_PART_SIZE = 100_000_000_000
HARD_FILE_LIMIT = 500_000_000_000
MANIFEST_FORMAT = "flare-core-parts-v1"
CHUNK = 8 * 1024 * 1024


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def read_token(path: str | None) -> str | None:
    if not path:
        return None
    token_path = Path(path).expanduser()
    try:
        token = token_path.read_text().strip()
    except OSError as exc:
        raise SystemExit(f"cannot read token file {token_path}: {exc}") from exc
    if not token:
        raise SystemExit(f"token file is empty: {token_path}")
    return token


def human_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    raise AssertionError


def sha256_file(path: Path, chunk_size: int = CHUNK) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def plan_parts(name: str, size: int, part_size: int) -> list[dict[str, Any]]:
    if part_size <= 0 or part_size > HARD_FILE_LIMIT:
        raise SystemExit(f"part size must be in [1, {HARD_FILE_LIMIT}] bytes")
    count = (size + part_size - 1) // part_size
    parts = []
    for index in range(count):
        offset = index * part_size
        length = min(part_size, size - offset)
        parts.append({
            "index": index,
            "name": f"{name}.part{index:03d}",
            "offset": offset,
            "size": length,
        })
    return parts


def hash_source(source: Path, parts: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Read the source once; return whole-file and per-part SHA-256 values."""
    whole = hashlib.sha256()
    part_digests = [hashlib.sha256() for _ in parts]
    with source.open("rb") as fh:
        for part, digest in zip(parts, part_digests):
            remaining = part["size"]
            while remaining:
                block = fh.read(min(CHUNK, remaining))
                if not block:
                    raise SystemExit(f"source ended early in {part['name']}")
                whole.update(block)
                digest.update(block)
                remaining -= len(block)
    return whole.hexdigest(), [d.hexdigest() for d in part_digests]


def make_part(source: Path, part: dict[str, Any], dest: Path) -> str:
    """Create one part atomically; return its SHA-256."""
    if dest.is_file() and dest.stat().st_size == part["size"]:
        # A previous interrupted run left the exact part; reuse it, but verify.
        eprint(f"part {part['index']:03d}: reusing {human_bytes(part['size'])}")
        return sha256_file(dest)

    tmp = dest.with_name(dest.name + ".tmp")
    digest = hashlib.sha256()
    with source.open("rb") as src, tmp.open("wb") as out:
        src.seek(part["offset"])
        remaining = part["size"]
        written = 0
        while remaining:
            block = src.read(min(CHUNK, remaining))
            if not block:
                raise SystemExit(f"source ended early in {part['name']}")
            out.write(block)
            digest.update(block)
            remaining -= len(block)
            written += len(block)
            if written % (10 * 1024 ** 3) < CHUNK:
                eprint(f"part {part['index']:03d}: split {human_bytes(written)} / "
                       f"{human_bytes(part['size'])}")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dest)
    return digest.hexdigest()


def remote_file_map(api: HfApi, repo: str, names: list[str], token: str | None,
                    repo_type: str | None) -> dict[str, RepoFile]:
    try:
        entries = api.get_paths_info(repo, names, repo_type=repo_type, token=token)
    except HfHubHTTPError as exc:
        eprint(f"warning: could not inspect remote paths: {exc}")
        return {}
    return {entry.path: entry for entry in entries if isinstance(entry, RepoFile)}


def upload_part(api: HfApi, repo: str, part: dict[str, Any], path: Path,
                token: str | None, repo_type: str | None, total: int) -> None:
    eprint(f"part {part['index']:03d}/{total - 1}: uploading {human_bytes(part['size'])} "
           f"as {part['name']}")
    commit = api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=part["name"],
        repo_id=repo,
        repo_type=repo_type,
        token=token,
        commit_message=f"core: add {part['name']} ({part['index'] + 1}/{total})",
    )
    commit_id = getattr(commit, "commit_id", None) or getattr(commit, "oid", None)
    eprint(f"part {part['index']:03d}: committed {commit_id or '<unknown>'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=DEFAULT_SOURCE,
                    help="local packed Flare core file")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="target Hugging Face repository")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset", "space"])
    ap.add_argument("--part-size", type=int, default=DEFAULT_PART_SIZE,
                    help="bytes per part (default 100 GB; must be below the 500 GB hard limit)")
    ap.add_argument("--work-dir", default=None,
                    help="directory for temporary part files; default: source directory")
    ap.add_argument("--token-file", default=None,
                    help="file containing a Hub write token; otherwise HF_TOKEN/cache is used")
    ap.add_argument("--endpoint", default=None, help="Hub endpoint override")
    ap.add_argument("--check", action="store_true",
                    help="show the plan and remote state; do not hash or upload")
    ap.add_argument("--json", action="store_true", help="machine-readable result")
    ap.add_argument("--force", action="store_true",
                    help="allow replacing an already-published manifest")
    ap.add_argument("--keep-parts", action="store_true",
                    help="keep local part files after successful upload")
    ap.add_argument("--no-space-check", action="store_true",
                    help="skip the local free-space check")
    args = ap.parse_args()

    source = Path(args.source).expanduser()
    if not source.is_file():
        eprint(f"source is missing or not a regular file: {source}")
        return 3
    size = source.stat().st_size
    if size <= 0:
        eprint(f"source is empty: {source}")
        return 3

    parts = plan_parts(source.name, size, args.part_size)
    for part in parts:
        part["sha256"] = None
    manifest_name = f"{source.name}.parts.json"
    total_parts = len(parts)

    plan = {
        "source": str(source),
        "repo": args.repo,
        "source_size": size,
        "part_size": args.part_size,
        "manifest": manifest_name,
        "parts": [{"index": p["index"], "name": p["name"], "size": p["size"]}
                  for p in parts],
    }
    if args.json and args.check:
        print(json.dumps(plan, indent=2))
    else:
        eprint(f"source: {source}")
        eprint(f"size:   {human_bytes(size)} ({size:,} bytes)")
        eprint(f"repo:   {args.repo}")
        eprint(f"parts:  {total_parts} x up to {human_bytes(args.part_size)}")
        eprint(f"manifest: {manifest_name}")

    token = read_token(args.token_file)
    api = HfApi(endpoint=args.endpoint, token=token)
    try:
        me = api.whoami(token=token)
        eprint(f"identity: {me.get('name')} ({me.get('type')})")
        api.repo_info(args.repo, repo_type=args.repo_type, token=token)
    except RepositoryNotFoundError as exc:
        eprint(f"repository not found or not visible: {args.repo}: {exc}")
        return 2
    except HfHubHTTPError as exc:
        eprint(f"Hub authentication/preflight error: {exc}")
        return 1

    names = [p["name"] for p in parts] + [manifest_name]
    remote = remote_file_map(api, args.repo, names, token, args.repo_type)
    remote_manifest = remote.get(manifest_name)
    if remote_manifest is not None and not args.force:
        eprint(f"manifest already exists: {manifest_name}; pass --force to replace it")
        return 2

    if args.check:
        for part in parts:
            entry = remote.get(part["name"])
            state = "present" if entry and entry.size == part["size"] else "missing"
            eprint(f"part {part['index']:03d}: {part['name']} {human_bytes(part['size'])} [{state}]")
        eprint(f"manifest: {manifest_name} "
               f"[{'present' if remote_manifest else 'missing'}]")
        return 0

    work_dir = Path(args.work_dir).expanduser() if args.work_dir else source.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    first_part_size = max(p["size"] for p in parts)
    if not args.no_space_check:
        free = shutil.disk_usage(work_dir).free
        required = first_part_size + (5 * 1024 ** 3)
        if free < required:
            eprint(f"not enough free space in {work_dir}: {human_bytes(free)} free, "
                   f"need at least {human_bytes(required)} for one part")
            return 1

    src_stat = source.stat()
    started = time.monotonic()
    eprint("hashing source once for the manifest and part checksums...")
    whole_sha, part_hashes = hash_source(source, parts)
    for part, digest in zip(parts, part_hashes):
        part["sha256"] = digest
    eprint(f"source sha256: {whole_sha}")
    eprint(f"hash complete in {time.monotonic() - started:.1f}s")

    for part in parts:
        entry = remote.get(part["name"])
        if entry is not None and entry.size == part["size"]:
            eprint(f"part {part['index']:03d}: already present remotely; skipping")
            continue

        part_path = work_dir / part["name"]
        local_sha = make_part(source, part, part_path)
        if local_sha != part["sha256"]:
            eprint(f"part {part['index']:03d}: local SHA-256 mismatch: "
                   f"{local_sha} != {part['sha256']}")
            return 1

        try:
            upload_part(api, args.repo, part, part_path, token, args.repo_type, total_parts)
        except KeyboardInterrupt:
            eprint(f"interrupted; part retained at {part_path}")
            return 130
        except (HfHubHTTPError, OSError) as exc:
            eprint(f"upload failed for {part['name']}: {exc}")
            eprint(f"part retained for resume at {part_path}")
            return 1

        # Verify the remote size before deleting the only local copy.
        refreshed = remote_file_map(api, args.repo, [part["name"]], token, args.repo_type)
        remote_entry = refreshed.get(part["name"])
        if remote_entry is None or remote_entry.size != part["size"]:
            eprint(f"part {part['index']:03d}: remote size verification failed")
            return 1
        if not args.keep_parts:
            part_path.unlink(missing_ok=True)
            eprint(f"part {part['index']:03d}: removed local copy")

    manifest = {
        "format": MANIFEST_FORMAT,
        "filename": source.name,
        "total_size": size,
        "sha256": whole_sha,
        "part_size": args.part_size,
        "parts": [{"index": p["index"], "name": p["name"], "size": p["size"],
                   "sha256": p["sha256"]} for p in parts],
    }
    manifest_path = work_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    eprint(f"manifest: uploading {manifest_name}")
    try:
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=manifest_name,
            repo_id=args.repo,
            repo_type=args.repo_type,
            token=token,
            commit_message="core: publish parts manifest",
        )
    except (HfHubHTTPError, OSError) as exc:
        eprint(f"manifest upload failed: {exc}")
        eprint(f"manifest retained at {manifest_path}")
        return 1

    if args.json:
        print(json.dumps({"repo": args.repo, "manifest": manifest_name,
                          "source_size": size, "sha256": whole_sha,
                          "parts": len(parts)}, indent=2))
    else:
        eprint(f"uploaded: {args.repo}/{manifest_name}")
        eprint(f"parts:    {len(parts)}")
        eprint(f"sha256:   {whole_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

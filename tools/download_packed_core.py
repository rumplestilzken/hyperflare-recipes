#!/usr/bin/env python3
"""Fetch a packed Flare core from a Hugging Face repository.

The packed core is intentionally one file. For payload-format cores that file is
typically a metadata-only ``model.safetensors``; a packed Flare core is an
extensionless file (the 10M core is ``dsv41f-ablit-tp4-10m-b2048``). This tool
resolves the repository commit, finds the primary core, downloads it with
Hugging Face's resumable transport into a staging directory, verifies the file
size and--when the Hub supplies an LFS SHA-256--the hash, then atomically
installs it at ``--dest``.

It is safe to use before rebuilding: a repository with no committed core file
exits with status 2 and the word ``NO_CORE``. A caller can use that exit code to
fall back to ``hf-lane prep``.

Examples:
    python3 tools/download_packed_core.py --check
    python3 tools/download_packed_core.py \\
        --token-file ~/.cache/huggingface/token.write
    python3 tools/download_packed_core.py --check --json

Exit codes:
    0  downloaded, already complete, or --check found a core
    1  transport, authentication, or verification failure
    2  no committed .safetensors core in the repository (rebuild required)
    3  local destination conflicts and --force was not given
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.hf_api import RepoFile

DEFAULT_REPO = "rumplestilzken/dsv41f-ablit-tp4-10m-b2048"
DEFAULT_DEST = "/home/nick/flare-runtime/dsv41f-ablit-tp4-10m-b2048"
DEFAULT_REVISION = "main"
COMPANION_RE = re.compile(r"-data-\d+-of-\d+\.safetensors$")
METADATA_NAMES = {
    ".gitattributes", ".gitignore", "README", "README.md", "LICENSE", "LICENSE.md",
    "NOTICE", "NOTICE.md", "publisher.json",
}
METADATA_SUFFIXES = (".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".py", ".sh")


def is_metadata(path: str) -> bool:
    name = Path(path).name
    return (name in METADATA_NAMES or name.startswith(".") or
            name.lower().endswith(METADATA_SUFFIXES))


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


def listing(entries: list[RepoFile]) -> str:
    return ", ".join(f"{e.path} ({human_bytes(e.size)})" for e in entries) or "<none>"


def resolve_core(entries: list[RepoFile], filename: str | None) -> RepoFile:
    if filename:
        matches = [e for e in entries if e.path == filename]
        if not matches:
            raise SystemExit(f"requested file not found: {filename}; available: {listing(entries)}")
        return matches[0]

    files = [e for e in entries if e.size and e.size > 0]

    # Payload-format cores use a metadata-only .safetensors primary. Keep the
    # existing preference for that form when it is present.
    safetensors = [e for e in files if e.path.endswith(".safetensors")]
    primary = [e for e in safetensors if not COMPANION_RE.search(e.path)]
    exact = [e for e in primary if e.path == "model.safetensors"]
    if exact:
        return exact[0]
    if len(primary) == 1:
        return primary[0]
    if len(primary) > 1:
        raise SystemExit(
            "multiple .safetensors files; pass --filename explicitly: " + listing(primary)
        )

    # Packed Flare cores are single extensionless files (the 10M core is
    # dsv41f-ablit-tp4-10m-b2048). Select the largest non-metadata file; require
    # a clear size winner so a README or a second unrelated artifact is not
    # silently chosen.
    candidates = [e for e in files if not is_metadata(e.path)]
    if not candidates:
        raise SystemExit(
            "NO_CORE: repository has no downloadable core file; rebuild with hf-lane prep"
        )
    candidates.sort(key=lambda e: e.size or 0, reverse=True)
    if len(candidates) == 1:
        return candidates[0]
    first, second = candidates[0], candidates[1]
    if first.size is not None and second.size is not None and first.size >= 2 * second.size:
        return first
    raise SystemExit(
        "multiple possible core files; pass --filename explicitly: " + listing(candidates)
    )


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_for(repo_file: RepoFile) -> str | None:
    if repo_file.lfs is not None:
        value = getattr(repo_file.lfs, "sha256", None)
        if isinstance(value, str) and value:
            return value.removeprefix("sha256:").lower()
    return None


def xet_for(repo_file: RepoFile) -> str | None:
    value = getattr(repo_file, "xet_hash", None)
    return value if isinstance(value, str) and value else None


def remote_tree(api: HfApi, repo: str, revision: str, token: str | None) -> tuple[Any, list[RepoFile]]:
    info = api.model_info(repo, revision=revision, token=token, files_metadata=True)
    entries = [
        item
        for item in api.list_repo_tree(
            repo, revision=info.sha, recursive=True, expand=True, token=token
        )
        if isinstance(item, RepoFile)
    ]
    return info, entries


def verify(path: Path, repo_file: RepoFile, expected_sha: str | None, allow_size_only: bool) -> None:
    if repo_file.size is None:
        raise SystemExit("remote file has no size; refusing to install")
    actual = path.stat().st_size
    if actual != repo_file.size:
        raise SystemExit(f"size mismatch: got {actual:,} bytes, expected {repo_file.size:,}")
    if expected_sha:
        eprint(f"verify: sha256 {expected_sha} ({human_bytes(actual)})")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise SystemExit(f"sha256 mismatch: got {actual_sha}, expected {expected_sha}")
        eprint("verify: ok")
    elif xet_for(repo_file):
        eprint(f"verify: size ok; Hub Xet hash {xet_for(repo_file)} "
               "(transport verified content)")
    elif allow_size_only:
        eprint("verify: size ok; Hub supplied no sha256 (--allow-size-only)")
    else:
        raise SystemExit(
            "Hub supplied no LFS sha256; pass --allow-size-only to accept size verification only"
        )


def existing_matches(path: Path, repo_file: RepoFile, expected_sha: str | None,
                     allow_size_only: bool) -> bool:
    if not path.is_file():
        return False
    if repo_file.size is None or path.stat().st_size != repo_file.size:
        return False
    if expected_sha:
        return sha256_file(path) == expected_sha
    return bool(xet_for(repo_file)) or allow_size_only


def source_record(repo: str, requested: str, commit: str, repo_file: RepoFile,
                  expected_sha: str | None) -> dict[str, Any]:
    return {
        "repo_id": repo,
        "requested_revision": requested,
        "resolved_commit": commit,
        "filename": repo_file.path,
        "size": repo_file.size,
        "sha256": expected_sha,
        "xet_hash": xet_for(repo_file),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repository id")
    ap.add_argument("--revision", default=DEFAULT_REVISION,
                    help="branch, tag, or commit to resolve (default: main)")
    ap.add_argument("--filename", default=None,
                    help="repository path of the core; default: model.safetensors or largest non-metadata file")
    ap.add_argument("--dest", default=DEFAULT_DEST,
                    help="destination file, or an existing directory to put the core in")
    ap.add_argument("--token-file", default=None,
                    help="file containing a Hub token; otherwise HF_TOKEN/cache is used")
    ap.add_argument("--endpoint", default=None, help="Hub endpoint override")
    ap.add_argument("--check", action="store_true",
                    help="resolve and verify metadata only; do not download")
    ap.add_argument("--json", action="store_true", help="machine-readable metadata")
    ap.add_argument("--force", action="store_true",
                    help="replace an existing destination after a verified download")
    ap.add_argument("--allow-size-only", action="store_true",
                    help="permit a Hub file with no LFS sha256 to be verified by size only")
    ap.add_argument("--no-space-check", action="store_true",
                    help="do not refuse a download for low free space")
    args = ap.parse_args()

    token = read_token(args.token_file)
    api = HfApi(endpoint=args.endpoint, token=token)

    try:
        info, entries = remote_tree(api, args.repo, args.revision, token)
    except RepositoryNotFoundError as exc:
        eprint(f"repository not found or not visible: {args.repo}: {exc}")
        return 1
    except EntryNotFoundError as exc:
        eprint(f"revision not found: {args.revision}: {exc}")
        return 2
    except HfHubHTTPError as exc:
        eprint(f"Hub error: {exc}")
        return 1

    try:
        core = resolve_core(entries, args.filename)
    except SystemExit as exc:
        eprint(str(exc))
        return 2

    expected_sha = sha256_for(core)
    record = source_record(args.repo, args.revision, info.sha, core, expected_sha)
    if args.json:
        print(json.dumps({"repo": args.repo, "commit": info.sha, "core": record,
                          "entries": [e.path for e in entries]}, indent=2))
    else:
        eprint(f"repo:   {args.repo}")
        eprint(f"commit: {info.sha}")
        eprint(f"core:   {core.path}")
        eprint(f"size:   {human_bytes(core.size)}")
        eprint(f"sha256: {expected_sha or 'not supplied by Hub'}")

    if args.check:
        if not args.json:
            print(core.path)
        return 0

    dest = Path(args.dest).expanduser()
    if dest.is_dir():
        dest = dest / Path(core.path).name
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if existing_matches(dest, core, expected_sha, args.allow_size_only):
            eprint(f"already complete: {dest}")
            print(dest)
            return 0
        if not args.force:
            eprint(f"destination exists but does not match the Hub metadata: {dest}")
            eprint("refusing to overwrite; pass --force after checking the local core")
            return 3

    if not args.no_space_check and core.size is not None:
        free = shutil.disk_usage(dest.parent).free
        # Leave room for the HF staging tree and normal filesystem headroom.
        # If an existing core is being replaced, it remains in place until the
        # staged copy has been verified, so budget for both files.
        required = core.size + (2 * 1024 ** 3)
        if dest.exists():
            required += core.size
        if free < required:
            eprint(f"not enough free space in {dest.parent}: "
                   f"{human_bytes(free)} free, need at least {human_bytes(required)}")
            return 1

    stage = dest.parent / f".{dest.name}.hf-stage"
    stage.mkdir(parents=True, exist_ok=True)
    eprint(f"download: {core.path} -> {dest}")
    try:
        downloaded = Path(hf_hub_download(
            repo_id=args.repo,
            filename=core.path,
            revision=info.sha,
            local_dir=str(stage),
            token=token,
            endpoint=args.endpoint,
        ))
    except KeyboardInterrupt:
        eprint(f"interrupted; resumable staging remains at {stage}")
        return 130
    except (EntryNotFoundError, RepositoryNotFoundError, HfHubHTTPError, OSError) as exc:
        eprint(f"download failed: {exc}")
        eprint(f"resumable staging remains at {stage}")
        return 1

    try:
        verify(downloaded, core, expected_sha, args.allow_size_only)
    except SystemExit as exc:
        eprint(str(exc))
        eprint(f"failed file retained at {downloaded}")
        return 1

    os.replace(downloaded, dest)
    sidecar = dest.with_name(dest.name + ".source.json")
    sidecar.write_text(json.dumps(record, indent=2) + "\n")
    shutil.rmtree(stage, ignore_errors=True)

    eprint(f"installed: {dest}")
    eprint(f"source:    {sidecar}")
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

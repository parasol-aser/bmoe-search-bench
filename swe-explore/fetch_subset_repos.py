#!/usr/bin/env python3
"""Check out each instance's repository at its base commit: repos/<instance_id>/.

One shallow fetch of exactly the base commit (`git fetch --depth 1 origin <sha>`),
a checkout, a check that HEAD is that commit, and then `.git` is removed: the
explorer gets a plain source snapshot, as in the official `fetch_repos.py`
(which downloads GitHub archives). A git fetch is used instead of an archive
because archives honour `export-ignore` and can silently drop tracked files.

No submodules, no LFS smudge, no hooks. Idempotent: a finished instance is
skipped. repos/_manifest.json records commit, file count and size per instance.

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
_lock = threading.Lock()


def git(args: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    base = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false",
            "-c", "advice.detachedHead=false", "-c", "protocol.file.allow=never"]
    return subprocess.run(base + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def tree_stats(path: Path) -> tuple[int, int]:
    files = size = 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            try:
                st = os.lstat(os.path.join(root, n))
            except OSError:
                continue
            files += 1
            size += st.st_blocks * 512
    return files, size


def fetch_one(inst: dict, repos_dir: Path, keep_git: bool, timeout: int) -> dict:
    iid, repo, sha = inst["instance_id"], inst["repo"], inst["base_commit"]
    dest = repos_dir / iid
    tmp = repos_dir / f".tmp-{iid}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        steps = [
            ["init", "-q"],
            ["remote", "add", "origin", f"https://github.com/{repo}.git"],
            ["fetch", "-q", "--depth", "1", "--no-tags", "origin", sha],
            ["checkout", "-q", "FETCH_HEAD"],
        ]
        for step in steps:
            p = git(step, tmp, timeout)
            if p.returncode != 0:
                raise RuntimeError(f"git {step[0]} failed: {p.stderr.strip()[-400:]}")
        head = git(["rev-parse", "HEAD"], tmp, 60).stdout.strip()
        if head != sha:
            raise RuntimeError(f"HEAD is {head}, wanted {sha}")
        if not keep_git:
            shutil.rmtree(tmp / ".git")
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    files, size = tree_stats(dest)
    return {"repo": repo, "base_commit": sha, "files": files, "bytes": size, "git_dir_kept": keep_git}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=Path, default=HERE / "subset.json")
    ap.add_argument("--repos-dir", type=Path, default=HERE / "repos")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per git command")
    ap.add_argument("--keep-git", action="store_true", help="keep the shallow .git directory")
    ap.add_argument("--max-total-gb", type=float, default=30.0, help="stop starting new checkouts above this")
    args = ap.parse_args()

    instances = json.loads(args.instances.read_text())["instances"]
    args.repos_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.repos_dir / "_manifest.json"
    manifest: dict[str, dict] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    todo = [i for i in instances
            if not (manifest.get(i["instance_id"], {}).get("base_commit") == i["base_commit"]
                    and (args.repos_dir / i["instance_id"]).is_dir())]
    print(f"{len(instances) - len(todo)} present, {len(todo)} to fetch")
    failed: list[str] = []

    def total_bytes() -> int:
        return sum(m.get("bytes", 0) for m in manifest.values())

    def job(inst: dict) -> tuple[dict, dict | None, str]:
        if total_bytes() > args.max_total_gb * 1e9:
            return inst, None, "disk cap reached"
        try:
            return inst, fetch_one(inst, args.repos_dir, args.keep_git, args.timeout), ""
        except Exception as exc:  # noqa: BLE001 - one bad repository must not stop the rest
            return inst, None, str(exc)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(job, i) for i in todo]):
            inst, info, err = fut.result()
            iid = inst["instance_id"]
            if info is None:
                failed.append(iid)
                print(f"FAIL {iid}: {err}")
                continue
            with _lock:
                manifest[iid] = info
                manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
            print(f"ok   {iid}  {info['files']} files  {info['bytes'] / 1e6:.0f} MB")

    wanted = {i["instance_id"] for i in instances}
    have = [m for k, m in manifest.items() if k in wanted]
    print(f"{len(have)}/{len(instances)} checked out for {args.instances.name}, "
          f"{sum(m['bytes'] for m in have) / 1e9:.2f} GB; whole repos dir manifest: {total_bytes() / 1e9:.2f} GB")
    if failed:
        raise SystemExit(f"{len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()

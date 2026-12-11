#!/usr/bin/env python3
"""Pick the deterministic stratified subset (subset.json) and the smoke set (smoke.json).

Strata are (source benchmark, language). Each stratum has a fixed quota (QUOTAS).
Inside a stratum:
  1. repositories whose GitHub-reported size exceeds --max-repo-mb are left out,
     unless the stratum cannot be filled without them;
  2. the remaining repositories are ordered smallest first;
  3. instances are drawn round-robin over that order (one per repository per
     round), so small repositories are favoured and no repository dominates;
  4. which instance of a repository is drawn is a seeded shuffle.

Stdlib only; reads data/instances.jsonl and data/repo_sizes.json (prepare_data.py).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 60 instances: 14 SWE-bench Verified, 16 SWE-bench-Pro, 30 SWE-bench Multilingual.
# Every one of the 10 languages gets at least 4.
QUOTAS = {
    ("verified", "python"): 14,
    ("pro", "python"): 4,
    ("pro", "go"): 5,
    ("pro", "js"): 5,
    ("pro", "ts"): 2,
    ("multilingual", "c"): 4,
    ("multilingual", "cpp"): 4,
    ("multilingual", "java"): 4,
    ("multilingual", "php"): 4,
    ("multilingual", "ruby"): 4,
    ("multilingual", "rust"): 4,
    ("multilingual", "go"): 2,
    ("multilingual", "js"): 2,
    ("multilingual", "ts"): 2,
}


def pick_stratum(rows: list[dict], quota: int, sizes: dict[str, int], max_kb: int, rng: random.Random) -> list[dict]:
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["instance_id"]):
        by_repo[r["repo"]].append(r)
    for repo in sorted(by_repo):
        rng.shuffle(by_repo[repo])

    def size(repo: str) -> int:
        return sizes.get(repo, 1 << 40)  # unknown size sorts last

    repos = sorted(by_repo, key=lambda repo: (size(repo), repo))
    small = [r for r in repos if size(r) <= max_kb]
    large = [r for r in repos if size(r) > max_kb]

    picked: list[dict] = []
    for pool in (small, large):  # large repositories only if the small ones run dry
        while len(picked) < quota and any(by_repo[r] for r in pool):
            for repo in pool:
                if by_repo[repo] and len(picked) < quota:
                    picked.append(by_repo[repo].pop())
    return picked


def slim(r: dict, sizes: dict[str, int]) -> dict:
    return {
        "instance_id": r["instance_id"],
        "dataset": r["dataset"],
        "language": r["language"],
        "repo": r["repo"],
        "base_commit": r["base_commit"],
        "repo_size_kb": sizes.get(r["repo"]),
    }


def pick_smoke(subset: list[dict], n: int) -> list[dict]:
    """Smallest repositories first: one per source benchmark, then new languages."""
    order = sorted(subset, key=lambda r: (r["repo_size_kb"] or 1 << 40, r["instance_id"]))
    smoke: list[dict] = []
    for dataset in ("verified", "multilingual", "pro"):
        smoke.append(next(r for r in order if r["dataset"] == dataset))
    for r in order:
        if len(smoke) >= n:
            break
        if r["language"] not in {s["language"] for s in smoke} and r["repo"] not in {s["repo"] for s in smoke}:
            smoke.append(r)
    return smoke[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-repo-mb", type=int, default=1024,
                    help="repositories above this GitHub-reported size are a last resort (default 1024)")
    ap.add_argument("--out", type=Path, default=HERE / "subset.json")
    ap.add_argument("--smoke-out", type=Path, default=HERE / "smoke.json")
    ap.add_argument("--smoke-n", type=int, default=5)
    args = ap.parse_args()

    rows = [json.loads(line) for line in (args.data / "instances.jsonl").open()]
    sizes = json.loads((args.data / "repo_sizes.json").read_text())
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["dataset"], r["language"])].append(r)

    subset: list[dict] = []
    for key in sorted(QUOTAS):
        # One generator per stratum, so changing a quota never reshuffles another stratum.
        rng = random.Random(f"{args.seed}:{key[0]}:{key[1]}")
        picked = pick_stratum(strata[key], QUOTAS[key], sizes, args.max_repo_mb * 1024, rng)
        if len(picked) < QUOTAS[key]:
            print(f"warning: stratum {key} has only {len(picked)} of {QUOTAS[key]}")
        subset.extend(slim(r, sizes) for r in picked)

    def dump(path: Path, items: list[dict], what: str) -> None:
        doc = {
            "description": what,
            "benchmark": "SWE-Explore-Bench/SWE-Explore-Bench bench.final.public.jsonl (848 instances)",
            "seed": args.seed,
            "max_repo_mb": args.max_repo_mb,
            "quotas": {f"{d}/{lang}": q for (d, lang), q in sorted(QUOTAS.items())},
            "counts": {
                "total": len(items),
                "by_dataset": dict(sorted(Counter(r["dataset"] for r in items).items())),
                "by_language": dict(sorted(Counter(r["language"] for r in items).items())),
                "repos": len({r["repo"] for r in items}),
            },
            "instances": items,
        }
        path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"{path.name}: {doc['counts']}")

    dump(args.out, subset, "Stratified subset of SWE-Explore (source benchmark x language, small repositories first)")
    dump(args.smoke_out, pick_smoke(subset, args.smoke_n), "Smoke set: 5 instances of subset.json from its smallest repositories")


if __name__ == "__main__":
    main()

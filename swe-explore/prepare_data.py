#!/usr/bin/env python3
"""Join the SWE-Explore benchmark file with its three source benchmarks.

The released benchmark file (data/bench.final.public.jsonl) carries the ground
truth but neither the issue text nor the base commit. Both come from the source
benchmark each instance was taken from:

    dataset == "verified"      -> princeton-nlp/SWE-bench_Verified   (test)
    dataset == "multilingual"  -> SWE-bench/SWE-bench_Multilingual   (test)
    dataset == "pro"           -> ScaleAI/SWE-bench_Pro, config "v1" (test)
                                  (its ids carry an "instance_" prefix)

Writes data/instances.jsonl: one row per instance with what an explorer may
see (issue, repo, base commit, language) and NO ground truth.

Also writes data/repo_sizes.json: the GitHub-reported repository size (KB),
which make_subset.py uses to favour repositories that are cheap to clone.

Needs pyarrow (the only third-party dependency of the whole harness).
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# SWE-bench Multilingual ships no language column. This is the language its
# paper files each repository under (JavaScript and TypeScript are one group
# there; they are split here by the repository's main language).
MULTILINGUAL_LANGUAGE = {
    "jqlang/jq": "c", "micropython/micropython": "c", "redis/redis": "c", "valkey-io/valkey": "c",
    "fmtlib/fmt": "cpp", "nlohmann/json": "cpp",
    "caddyserver/caddy": "go", "gin-gonic/gin": "go", "gohugoio/hugo": "go",
    "hashicorp/terraform": "go", "prometheus/prometheus": "go",
    "apache/druid": "java", "apache/lucene": "java", "google/gson": "java",
    "javaparser/javaparser": "java", "projectlombok/lombok": "java", "reactivex/rxjava": "java",
    "axios/axios": "js", "babel/babel": "js", "immutable-js/immutable-js": "js",
    "mrdoob/three.js": "js", "preactjs/preact": "js",
    "facebook/docusaurus": "ts", "vuejs/core": "ts",
    "briannesbitt/carbon": "php", "laravel/framework": "php",
    "php-cs-fixer/php-cs-fixer": "php", "phpoffice/phpspreadsheet": "php",
    "faker-ruby/faker": "ruby", "fastlane/fastlane": "ruby", "fluent/fluentd": "ruby",
    "jekyll/jekyll": "ruby", "jordansissel/fpm": "ruby", "rubocop/rubocop": "ruby",
    "astral-sh/ruff": "rust", "burntsushi/ripgrep": "rust", "nushell/nushell": "rust",
    "sharkdp/bat": "rust", "tokio-rs/axum": "rust", "tokio-rs/tokio": "rust",
    "uutils/coreutils": "rust",
}


def read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def fetch_repo_sizes(repos: list[str], cache: Path) -> dict[str, int]:
    """GitHub's `size` (KB, whole history) per repo, through the search API.

    The search API takes several `repo:` qualifiers per call, so all repos fit
    in a handful of unauthenticated requests. Results are cached.
    """
    sizes: dict[str, int] = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [r for r in repos if r not in sizes]
    for i in range(0, len(todo), 8):
        batch = todo[i:i + 8]
        q = " ".join(f"repo:{r}" for r in batch) + " fork:true"
        url = "https://api.github.com/search/repositories?per_page=100&q=" + urllib.parse.quote(q)
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "User-Agent": "swe-explore-harness"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                items = json.load(resp).get("items", [])
        except Exception as exc:  # noqa: BLE001 - search rejects a batch naming a moved repo (422)
            print(f"  search failed for {batch}: {exc}")
            items = []
        by_name = {it["full_name"].lower(): it["size"] for it in items}
        for r in batch:
            if r.lower() in by_name:
                sizes[r] = by_name[r.lower()]
        cache.write_text(json.dumps(sizes, indent=1, sort_keys=True))
        time.sleep(7)  # unauthenticated search: 10 requests per minute
    # A renamed or moved repository is invisible to search under its old name;
    # the repos endpoint redirects to wherever it lives now.
    for r in [r for r in repos if r not in sizes]:
        req = urllib.request.Request(f"https://api.github.com/repos/{r}",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": "swe-explore-harness"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                sizes[r] = json.load(resp)["size"]
        except Exception as exc:  # noqa: BLE001 - a missing size only loses the size preference
            print(f"  no size for {r}: {exc}")
        cache.write_text(json.dumps(sizes, indent=1, sort_keys=True))
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--no-sizes", action="store_true", help="skip the GitHub repo-size lookup")
    args = ap.parse_args()

    bench = [json.loads(line) for line in (args.data / "bench.final.public.jsonl").open()]
    src = args.data / "sources"
    verified = {r["instance_id"]: r for r in read_parquet(src / "verified.parquet")}
    multilingual = {r["instance_id"]: r for r in read_parquet(src / "multilingual.parquet")}
    pro = {r["instance_id"].removeprefix("instance_"): r for r in read_parquet(src / "pro_v1.parquet")}

    out = []
    for rec in bench:
        iid, dataset = rec["instance_id"], rec["dataset"]
        if dataset == "verified":
            s = verified[iid]
            language = "python"
        elif dataset == "multilingual":
            s = multilingual[iid]
            language = MULTILINGUAL_LANGUAGE[s["repo"]]
        elif dataset == "pro":
            s = pro[iid]
            language = s["repo_language"]
        else:
            raise SystemExit(f"unknown dataset {dataset!r} for {iid}")
        gt = rec["ground_truth"]
        out.append({
            "instance_id": iid,
            "dataset": dataset,
            "language": language,
            "repo": s["repo"],
            "base_commit": s["base_commit"],
            "repo_dir": rec["repo_dir"],
            "problem_statement": s["problem_statement"],
            # Sizes only, for subset selection; the regions themselves stay in the bench file.
            "num_core_regions": len(gt.get("read_core_regions") or []),
        })
    with (args.data / "instances.jsonl").open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} instances -> {args.data / 'instances.jsonl'}")

    if not args.no_sizes:
        repos = sorted({r["repo"] for r in out})
        sizes = fetch_repo_sizes(repos, args.data / "repo_sizes.json")
        missing = [r for r in repos if r not in sizes]
        print(f"repo sizes: {len(sizes)}/{len(repos)}" + (f", missing: {missing}" if missing else ""))


if __name__ == "__main__":
    main()

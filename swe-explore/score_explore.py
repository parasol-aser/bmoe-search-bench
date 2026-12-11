#!/usr/bin/env python3
"""Score SWE-Explore predictions with the official evaluator.

Every metric value comes from `ExploreEvaluator` in the official repository
(third_party/official-code/eval.py), loaded from that file; the metric list is
read out of the official eval_runner.py. Nothing is reimplemented. What this
script adds around it:

  * top-k slicing of the prediction (official eval_runner: preds[:k], k=5);
  * discarding invalid paths / empty intervals and clipping to the file
    (paper, appendix C), through explore_common.normalize_regions;
  * the per-file line counts the evaluator takes (official _build_file_line_counts:
    only used to resolve end=-1, which the released ground truth never uses);
  * averaging per instance, overall and per language / source benchmark, with an
    instance that has no prediction scored as an empty one (zeros; appendix C);
  * mean turns, tokens and wall time.

Usage:
    python score_explore.py --predictions runs/MODEL/predictions.jsonl --instances subset.json
    python score_explore.py --oracle --instances subset.json      # sanity check of the wiring
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

from explore_common import (DEFAULT_DATA, DEFAULT_REPOS, DEFAULT_TOP_K, HERE, load_instance_list,
                            load_instance_table, normalize_regions)

OFFICIAL = HERE / "third_party" / "official-code"

# The paper's main tables (5 and 6), in their column order, as the official metric names.
PAPER_COLUMNS = [
    ("HitReg", "hit_region_rate"), ("Prec", "precision"), ("Rec", "recall"), ("F1", "f1_score"),
    ("HitFile", "hit_file_rate"), ("nDCG@500", "ndcg_at_500"), ("Rec@500", "recall_at_500"),
    ("FUH", "first_useful_hit"), ("CtxEff", "context_efficiency"), ("NoiseReg", "noise_region_rate"),
]
EFFICIENCY_FIELDS = ["turns", "wall_time_s", "prompt_tokens", "completion_tokens", "total_tokens"]


def load_official(official: Path):
    """The official ExploreEvaluator class and METRICS list, without importing the runner's dependencies."""
    spec = importlib.util.spec_from_file_location("swe_explore_official_eval", official / "eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metrics = None
    for node in ast.parse((official / "eval_runner.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "METRICS" for t in node.targets):
            metrics = ast.literal_eval(node.value)
    if not metrics:
        raise SystemExit(f"METRICS not found in {official / 'eval_runner.py'}")
    return module.ExploreEvaluator, metrics


def gt_line_counts(gt: dict, repo_dir: Path) -> dict[str, int]:
    """Official eval_runner._build_file_line_counts, for one instance."""
    paths = {r["path"] for r in gt.get("read_core_regions") or []}
    for regions in (gt.get("read_optional_regions_map") or {}).values():
        paths.update(r["path"] for r in regions)
    counts = {}
    for rel in paths:
        f = repo_dir / rel
        if f.is_file():
            try:
                counts[rel] = len(f.read_text(errors="ignore").splitlines())
            except OSError:
                pass
    return counts


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict], metrics: list[str]) -> dict:
    """rows: per-instance records with 'metrics' and the efficiency fields (None when there was no run)."""
    out: dict = {"n": len(rows), "n_with_prediction": sum(1 for r in rows if r["has_prediction"]),
                 "n_nonempty": sum(1 for r in rows if r["num_regions"] > 0)}
    status: dict[str, int] = defaultdict(int)
    for r in rows:
        status[r["status"]] += 1
    out["status"] = dict(sorted(status.items()))
    out["metrics"] = {m: mean([r["metrics"][m] for r in rows]) for m in metrics}
    ran = [r for r in rows if r["has_prediction"]]
    out["efficiency"] = {f"mean_{f}": mean([r[f] for r in ran if r.get(f) is not None]) for f in EFFICIENCY_FIELDS}
    out["efficiency"]["sum_wall_time_s"] = sum(r["wall_time_s"] or 0 for r in ran)
    out["efficiency"]["sum_total_tokens"] = sum(r["total_tokens"] or 0 for r in ran)
    out["efficiency"]["mean_predicted_lines"] = mean([r["predicted_lines"] for r in ran])
    return out


def print_table(title: str, groups: dict[str, dict]) -> None:
    print(f"\n{title}")
    head = f"{'':<14}{'n':>4}{'sub':>5} " + " ".join(f"{name:>8}" for name, _ in PAPER_COLUMNS) + \
        f" {'turns':>6}{'tokens':>9}{'wall_s':>8}"
    print(head)
    for name, s in groups.items():
        eff = s["efficiency"]

        def num(v, fmt):
            return format(v, fmt) if v is not None else "-"

        print(f"{name:<14}{s['n']:>4}{s['n_nonempty']:>5} "
              + " ".join(f"{s['metrics'][key]:>8.3f}" for _, key in PAPER_COLUMNS)
              + f" {num(eff['mean_turns'], '6.1f'):>6}{num(eff['mean_total_tokens'], '9.0f'):>9}"
                f"{num(eff['mean_wall_time_s'], '8.1f'):>8}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, help="predictions.jsonl written by run_explore.py")
    ap.add_argument("--oracle", action="store_true",
                    help="score the ground-truth core regions themselves instead of a predictions file")
    ap.add_argument("--instances", type=Path, default=None,
                    help="the instance list the run was meant to cover (subset.json); instances without a "
                         "prediction score zero. Default: the instances present in the predictions file")
    ap.add_argument("--bench", type=Path, default=DEFAULT_DATA / "bench.final.public.jsonl")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS)
    ap.add_argument("--official", type=Path, default=OFFICIAL, help="checkout of Qiushao-E/SWE-Explore-Bench")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--no-validate", action="store_true",
                    help="score regions exactly as stored: no path check, no clipping (official runner behaviour)")
    ap.add_argument("--out", type=Path, default=None, help="summary JSON (default: summary.json beside the predictions)")
    ap.add_argument("--per-instance-out", type=Path, default=None,
                    help="per-instance scores JSONL (default: scores.jsonl beside the predictions)")
    args = ap.parse_args()
    if bool(args.predictions) == bool(args.oracle):
        raise SystemExit("give exactly one of --predictions and --oracle")

    ExploreEvaluator, metrics = load_official(args.official)
    evaluator = ExploreEvaluator(args.bench)
    table = load_instance_table(args.data)

    preds: dict[str, dict] = {}
    model = "oracle"
    if args.predictions:
        for line in args.predictions.open():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            preds[row["instance_id"]] = row  # a rerun's row replaces the earlier one
            model = row.get("model", model)
    if args.instances:
        ids = [i["instance_id"] for i in load_instance_list(args.instances)]
    elif args.oracle:
        ids = list(evaluator.bench_data_dict)
    else:
        ids = list(preds)
    unknown = [i for i in ids if i not in evaluator.bench_data_dict]
    if unknown:
        raise SystemExit(f"{len(unknown)} instance ids are not in {args.bench}: {unknown[:3]}")
    extra = sorted(set(preds) - set(ids))
    if extra:
        print(f"note: {len(extra)} predictions are outside the instance list and are ignored", file=sys.stderr)

    rows = []
    missing_repos = 0
    for iid in ids:
        gt = evaluator.bench_data_dict[iid]["ground_truth"]
        repo_dir = args.repos_dir / iid
        have_repo = repo_dir.is_dir()
        missing_repos += not have_repo
        pred = preds.get(iid)
        if args.oracle:
            raw, status = list(gt.get("read_core_regions") or []), "oracle"
        elif pred is None:
            raw, status = [], "missing"
        else:
            raw, status = pred.get("regions") or [], pred.get("status", "unknown")
        if args.no_validate or not have_repo:
            regions, _dropped = normalize_regions(raw, None, args.top_k)
        else:
            regions, _dropped = normalize_regions(raw, repo_dir, args.top_k)
        tuples = [(r["path"], r["start"], r["end"]) for r in regions]

        evaluator._current_instance_id = iid  # as eval_runner._score_instance sets them
        evaluator._current_file_line_counts = gt_line_counts(gt, repo_dir) if have_repo else {}
        scores = {m: getattr(evaluator, f"evaluate_{m}")(tuples, gt) for m in metrics}

        usage = (pred or {}).get("usage") or {}
        info = table.get(iid, {})
        rows.append({
            "instance_id": iid, "dataset": info.get("dataset"), "language": info.get("language"),
            "status": status, "has_prediction": pred is not None or args.oracle,
            "num_regions": len(regions), "regions": regions,
            "predicted_lines": sum(r["end"] - r["start"] + 1 for r in regions if r["end"] >= r["start"]),
            "metrics": scores,
            "turns": (pred or {}).get("turns"), "wall_time_s": (pred or {}).get("wall_time_s"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        })
    if missing_repos:
        print(f"warning: {missing_repos} instances have no checkout under {args.repos_dir}; their regions were "
              "scored without the path check and clipping", file=sys.stderr)

    def group(key: str) -> dict[str, dict]:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            buckets[str(r[key])].append(r)
        return {k: summarize(v, metrics) for k, v in sorted(buckets.items())}

    summary = {
        "model": model,
        "predictions": str(args.predictions) if args.predictions else None,
        "instances": str(args.instances) if args.instances else None,
        "top_k": args.top_k,
        "validated_against_checkout": not args.no_validate,
        "scorer": "official ExploreEvaluator (Qiushao-E/SWE-Explore-Bench eval.py)",
        "paper_columns": {name: key for name, key in PAPER_COLUMNS},
        "overall": summarize(rows, metrics),
        "by_language": group("language"),
        "by_dataset": group("dataset"),
    }

    base = args.predictions.parent if args.predictions else HERE / "runs" / "oracle"
    out = args.out or base / "summary.json"
    per = args.per_instance_out or base / "scores.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    per.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    with per.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"model: {model}   top_k: {args.top_k}   instances: {len(rows)}   status: {summary['overall']['status']}")
    print_table("overall", {"all": summary["overall"]})
    print_table("by language", summary["by_language"])
    print_table("by source benchmark", summary["by_dataset"])
    print(f"\nsummary -> {out}\nper-instance -> {per}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Side-by-side results for the model tags given (default: every run found), written as Markdown.

Scores are averaged over the items EVERY listed model finished, so the columns compare like with like
(the per-run summary.json files average over the whole item list, counting unrun items as zero).
Reads only what the runners and scorers already wrote; run the scorers first (bench.sh does).

usage: report.py [tag ...] [--out results.md]
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWE_COLS = [("HitFile", "hit_file_rate"), ("HitReg", "hit_region_rate"), ("Prec", "precision"), ("Rec", "recall"),
            ("F1", "f1_score"), ("nDCG@500", "ndcg_at_500"), ("Rec@500", "recall_at_500"), ("CtxEff", "context_efficiency")]


def jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mem_peak_gb(tag):
    """Peak sampled footprint of the engine across this tag's runs, in GB (memwatch.sh: '13G' or '9537M')."""
    peak = None
    for path in glob.glob(os.path.join(ROOT, "logs", f"mem-{tag}-*.txt")):
        for line in open(path):
            parts = line.split()
            m = re.fullmatch(r"([\d.]+)([KMG])\+?", parts[1]) if len(parts) > 1 else None
            if m:
                gb = float(m.group(1)) * {"K": 1 / 1048576, "M": 1 / 1024, "G": 1.0}[m.group(2)]
                peak = gb if peak is None or gb > peak else peak
    return peak


def speeds(timing_rows):
    pn = sum(t.get("prompt_n", 0) for t in timing_rows)
    pms = sum(t.get("prompt_ms", 0) for t in timing_rows)
    gn = sum(t.get("predicted_n", 0) for t in timing_rows)
    gms = sum(t.get("predicted_ms", 0) for t in timing_rows)
    return (pn / pms * 1000 if pms else None, gn / gms * 1000 if gms else None)


def swe(tags):
    scores = {t: {r["instance_id"]: r for r in jsonl(f"{ROOT}/swe-explore/runs/{t}/scores.jsonl") if r.get("has_prediction")}
              for t in tags}
    preds = {t: {r["instance_id"]: r for r in jsonl(f"{ROOT}/swe-explore/runs/{t}/predictions.jsonl")} for t in tags}
    tags = [t for t in tags if scores[t]]
    if not tags:
        return "No SWE-Explore runs scored yet.\n"
    common = set.intersection(*(set(scores[t]) for t in tags))
    rows = []
    for t in tags:
        rs = [scores[t][i] for i in common]
        ps = [preds[t][i] for i in common if i in preds[t]]
        pre, gen = speeds([p.get("timings") or {} for p in ps])
        rows.append([t] + [fmt(mean([r["metrics"].get(k) for r in rs])) for _, k in SWE_COLS]
                    + [sum(1 for p in ps if p.get("status") == "forced_submit"), fmt(mean([p.get("turns") for p in ps]), 1),
                       fmt(mean([p.get("wall_time_s") for p in ps]) / 60 if ps else None, 1), fmt(pre, 0), fmt(gen, 1)])
    head = ["model"] + [c for c, _ in SWE_COLS] + ["forced", "turns", "min/item", "prefill tok/s", "decode tok/s"]
    return f"Items every model finished: {len(common)}\n\n" + table(head, rows) + "\n"


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    tags = args or sorted({os.path.basename(os.path.dirname(p))
                           for p in glob.glob(f"{ROOT}/swe-explore/runs/*/scores.jsonl")} - {"oracle", "smoke-mock"})
    mem = table(["model", "peak engine footprint (GB)"], [[t, fmt(mem_peak_gb(t), 1)] for t in tags])
    text = ("## SWE-Explore\n\n" + swe(tags)
            + "\n## Engine memory\n\n" + mem + "\n")
    print(text)
    if out:
        open(out, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()

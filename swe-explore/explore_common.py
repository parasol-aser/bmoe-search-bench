"""What run_explore.py and score_explore.py share. Stdlib only."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data"
DEFAULT_REPOS = HERE / "repos"
DEFAULT_TOP_K = 5  # the paper fixes K=5 for every explorer (section 4.1)


class SandboxError(Exception):
    """A path that does not stay inside the repository checkout."""


def load_instance_list(path: Path) -> list[dict]:
    """subset.json / smoke.json: {"instances": [{instance_id, ...}]}; a bare list of ids or rows also works."""
    doc = json.loads(Path(path).read_text())
    items = doc["instances"] if isinstance(doc, dict) else doc
    return [{"instance_id": it} if isinstance(it, str) else it for it in items]


def load_instance_table(data_dir: Path) -> dict[str, dict]:
    """data/instances.jsonl (prepare_data.py): issue text, repo, commit, language per instance."""
    table = {}
    with (Path(data_dir) / "instances.jsonl").open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                table[row["instance_id"]] = row
    return table


def resolve_in_repo(root: Path, rel: str) -> Path:
    """Resolve `rel` under `root` (already resolved), refusing anything that leaves it.

    Symlinks are resolved first, so a link pointing outside the checkout is refused too.
    """
    rel = (rel or ".").strip().replace("\\", "/")
    root_s = str(root)
    for prefix in (root_s + "/", "/testbed/", "/app/", "/workspace/"):
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
            break
    if rel in (root_s, "/testbed", "/app", "/workspace"):
        rel = "."
    rel = rel.lstrip("/")
    while rel.startswith("./"):
        rel = rel[2:]
    candidate = (root / rel).resolve()
    if candidate != root and root not in candidate.parents:
        raise SandboxError(f"path is outside the repository: {rel}")
    return candidate


def read_lines(path: Path) -> list[str]:
    """A file's lines the way `cat -n` / `sed -n` number them (split on newlines only)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


_REGION_STR = re.compile(r"^\s*[-*]?\s*`?([^\s`:]+?)`?(?::|#L|\s+)(?:L|lines?\s*)?(\d+)\s*(?:-|–|:|to|,)\s*L?(\d+)\s*$")


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def coerce_region(item: Any) -> tuple[str, int | None, int | None] | None:
    """One submitted region in any of the shapes models produce -> (path, start, end)."""
    if isinstance(item, str):
        m = _REGION_STR.match(item)
        if m:
            return m.group(1), int(m.group(2)), int(m.group(3))
        item = item.strip().lstrip("-* ").strip("`")
        return (item, None, None) if item and " " not in item else None
    if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
        nums = [x for x in item[1:] if isinstance(x, (int, float))]
        return item[0], (int(nums[0]) if nums else None), (int(nums[1]) if len(nums) > 1 else None)
    if not isinstance(item, dict):
        return None
    path = _first(item, ("path", "file", "file_path", "filepath", "filename"))
    if not isinstance(path, str) or not path.strip():
        return None
    start = _first(item, ("start_line", "start", "line_start", "begin", "from"))
    end = _first(item, ("end_line", "end", "line_end", "stop", "to"))
    lines = item.get("lines")
    if start is None and isinstance(lines, (list, tuple)) and len(lines) == 2:
        start, end = lines
    if start is None and isinstance(lines, str):
        m = re.match(r"\s*(\d+)\s*-\s*(\d+)", lines)
        if m:
            start, end = m.group(1), m.group(2)

    def to_int(v: Any) -> int | None:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    return path.strip(), to_int(start), to_int(end)


def normalize_regions(raw: Any, repo_root: Path | None, top_k: int) -> tuple[list[dict], list[dict]]:
    """Submitted regions -> the list that is scored, plus what was dropped and why.

    Order of operations, and where each rule comes from:
      1. keep the first `top_k` regions as submitted   (official eval_runner: preds[:k])
      2. drop regions whose path is not a file in the checkout, and empty intervals
                                                        (paper, appendix C: "Predictions with
                                                        invalid paths or empty intervals are
                                                        discarded before scoring")
      3. clip intervals to the file                     (paper, appendix C: "clipped interval")
    A region without line numbers means the whole file (official parser: start=1, end=-1).
    With repo_root=None only step 1 and the shape coercion are applied.
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    if isinstance(raw, dict):
        raw = raw.get("regions") or raw.get("files") or []
    if not isinstance(raw, list):
        return [], [{"region": repr(raw)[:200], "reason": "not a list"}]
    root = repo_root.resolve() if repo_root is not None else None
    for item in raw[:top_k]:
        reg = coerce_region(item)
        if reg is None:
            dropped.append({"region": repr(item)[:200], "reason": "unparseable"})
            continue
        path, start, end = reg
        if root is None:
            kept.append({"path": path, "start": start if start is not None else 1,
                         "end": end if end is not None else -1})
            continue
        try:
            fpath = resolve_in_repo(root, path)
        except SandboxError:
            dropped.append({"region": path, "reason": "outside repository"})
            continue
        if not fpath.is_file():
            dropped.append({"region": path, "reason": "no such file"})
            continue
        rel = fpath.relative_to(root).as_posix()
        try:
            n = len(read_lines(fpath))
        except OSError as exc:
            dropped.append({"region": rel, "reason": f"unreadable: {exc}"})
            continue
        s = 1 if start is None else start
        e = n if end is None or end == -1 else end
        if s < 0:  # official convention: negative start counts from the end of the file
            s = n + s + 1
        if e < s:
            s, e = e, s
        s, e = max(1, s), min(n, e)
        if n < 1 or s > e:
            dropped.append({"region": f"{rel}:{start}-{end}", "reason": "empty interval after clipping"})
            continue
        kept.append({"path": rel, "start": s, "end": e})
    for item in raw[top_k:]:
        dropped.append({"region": repr(item)[:200], "reason": f"beyond top {top_k}"})
    return kept, dropped

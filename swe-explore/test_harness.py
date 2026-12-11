#!/usr/bin/env python3
"""Offline checks of the harness pieces that the mock run does not reach. Run: python test_harness.py"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import run_explore as rx
from explore_common import normalize_regions


def make_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "core.py").write_text("".join(f"line {i} needle\n" if i % 5 == 0 else f"line {i}\n"
                                                           for i in range(1, 501)))
    (repo / "src" / "util.go").write_text("package util\n// needle here\nfunc A() {}\n")
    (repo / "README.md").write_text("# readme\nneedle\n")
    (repo / "blob.bin").write_bytes(b"\0\1\2needle\0")
    (tmp / "secret.txt").write_text("needle outside\n")
    os.symlink(tmp / "secret.txt", repo / "link_out.txt")
    os.symlink(tmp, repo / "dir_out")
    return repo


def test_tools(repo: Path, rg: str | None) -> None:
    t = rx.RepoTools(repo, rg_path=rg, output_chars=6000, read_max_lines=150)
    out = t.call("grep", {"pattern": "needle"})
    assert "README.md:2:needle" in out and "core.py:5:line 5 needle" in out, out
    assert "secret" not in out and "dir_out" not in out and "blob.bin" not in out, out  # no escape through symlinks
    assert "more matches not shown" in out  # 100 hits in core.py, capped at 60 lines
    assert t.call("grep", {"pattern": "needle", "glob": "*.go"}).strip() == "src/util.go:2:// needle here"
    assert t.call("grep", {"pattern": "NEEDLE", "path": "src/pkg"}) == "no matches"
    assert "core.py:10:" in t.call("grep", {"pattern": "NEEDLE", "path": "src/pkg", "ignore_case": True})
    assert "core.py:10:" in t.call("grep", {"pattern": "needle", "path": "src/pkg/core.py"})
    assert t.call("grep", {"pattern": "-e"}) == "no matches"  # a pattern is never read as an option
    for bad in ({"pattern": "x", "path": "../"}, {"pattern": "x", "path": "/etc"}, {"pattern": "x", "path": "dir_out"},
                {"pattern": "(unclosed"}):
        try:
            t.call("grep", bad)
            raise AssertionError(f"accepted {bad}")
        except rx.ToolError:
            pass

    assert t.call("find_files", {"pattern": "*.py"}) == "src/pkg/core.py"
    assert t.call("find_files", {"pattern": "src/**/*.{py,go}"}).split() == ["src/pkg/core.py", "src/util.go"]
    assert t.call("find_files", {"pattern": "*.go", "path": "src"}) == "src/util.go"
    assert "secret" not in t.call("find_files", {"pattern": "*.txt"})
    assert t.call("list_dir", {}).splitlines()[1:] == ["README.md", "blob.bin", "dir_out/", "link_out.txt", "src/"]

    out = t.call("read_file", {"path": "src/pkg/core.py"})
    assert out.splitlines()[1] == "1\tline 1" and "\n150\tline 150 needle" in out and "151\t" not in out, out[-200:]
    assert "[lines 1-150 of 500]" in out
    out = t.call("read_file", {"path": "src/pkg/core.py", "start_line": 400, "end_line": 900})
    assert "400\tline 400 needle" in out and "500\tline 500 needle" in out
    out = t.call("read_file", {"path": "src/pkg/core.py", "start_line": 1, "end_line": 300})
    assert "continue with start_line=151" in out
    for bad in ({"path": "link_out.txt"}, {"path": "../secret.txt"}, {"path": "dir_out/secret.txt"},
                {"path": "blob.bin"}, {"path": "src"}, {"path": "nope"}, {"path": "README.md", "start_line": 99}):
        try:
            t.call("read_file", bad)
            raise AssertionError(f"accepted {bad}")
        except rx.ToolError:
            pass
    small = rx.RepoTools(repo, rg_path=rg, output_chars=300, read_max_lines=150)
    out = small.call("read_file", {"path": "src/pkg/core.py"})
    assert len(out) <= 300 and "continue with start_line=" in out, out


def test_regions(repo: Path) -> None:
    raw = [{"path": "src/pkg/core.py", "start_line": 490, "end_line": 9999},  # clipped
           {"file": "./src/util.go", "start": 3, "end": 1},                    # swapped
           "README.md:1-2",
           {"path": "missing.py", "start_line": 1, "end_line": 2},             # dropped
           {"path": "link_out.txt", "start_line": 1, "end_line": 1},           # dropped: leaves the repo
           {"path": "src/util.go"}]                                             # beyond top 5
    kept, dropped = normalize_regions(raw, repo, 5)
    assert kept == [{"path": "src/pkg/core.py", "start": 490, "end": 500}, {"path": "src/util.go", "start": 1, "end": 3},
                    {"path": "README.md", "start": 1, "end": 2}], kept
    assert [d["reason"] for d in dropped] == ["no such file", "outside repository", "beyond top 5"], dropped
    kept, _ = normalize_regions([{"path": "src/util.go"}, {"path": "src/pkg/core.py", "start_line": 600, "end_line": 700}], repo, 5)
    assert kept == [{"path": "src/util.go", "start": 1, "end": 3}], kept  # whole file; interval past the end dropped
    kept, _ = normalize_regions([{"path": f"{repo.resolve()}/README.md", "start_line": 1, "end_line": 1},
                                 {"path": "/testbed/src/util.go", "start_line": 2, "end_line": 2}], repo, 5)
    assert [k["path"] for k in kept] == ["README.md", "src/util.go"], kept


def test_parsing() -> None:
    p = rx.parse_text_actions
    assert p('<think>{"name":"grep","arguments":{"pattern":"no"}}</think>\n<tool_call>\n{"name": "grep", "arguments": '
             '{"pattern": "a{2}"}}\n</tool_call>', final=False) == [("grep", {"pattern": "a{2}"})]
    assert p('```json\n{"tool": "read_file", "parameters": {"path": "a.py"}}\n```', final=False) == \
        [("read_file", {"path": "a.py"})]
    assert p('{"name": "submit", "arguments": "{\\"regions\\": [{\\"path\\": \\"a.py\\"}]}"}', final=False) == \
        [("submit", {"regions": [{"path": "a.py"}]})]
    assert p('Answer: [{"path": "a.py", "start_line": 1, "end_line": 2}]', final=False) == \
        [("submit", {"regions": [{"path": "a.py", "start_line": 1, "end_line": 2}]})]
    assert p("I looked at a/b.py:10-20 and {not json}", final=False) == []
    assert p("a/b.py:10-20\n- c.go:1-5", final=True)[0][1]["regions"] == [
        {"path": "a/b.py", "start_line": 10, "end_line": 20}, {"path": "c.go", "start_line": 1, "end_line": 5}]
    assert p("RELEVANT_FILES:\n- x/y.rs:3-9\n", final=False) == [("submit", {"regions": [
        {"path": "x/y.rs", "start_line": 3, "end_line": 9}]})]
    calls = rx.normalize_tool_calls([{"function": {"name": "functions.grep", "arguments": {"pattern": "x"}}}])
    assert calls[0]["function"] == {"name": "grep", "arguments": '{"pattern": "x"}'} and calls[0]["id"] == "call_0"


def test_fit() -> None:
    hist = [{"role": "system", "content": "S" * 300}, {"role": "user", "content": "ISSUE " + "i" * 600}]
    for n in range(12):
        hist.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{n}.py"})}}]})
        hist.append({"role": "tool", "tool_call_id": f"c{n}", "content": "x" * 3000, "_kind": "tool_result",
                     "_paths": [f"f{n}.py"]})
    before = json.dumps(hist)

    def check(budget: int) -> tuple[list[dict], dict]:
        msgs, info = rx.fit_messages(hist, None, budget, 3.0)
        assert rx.est_tokens(msgs, None, 3.0) <= budget, (budget, rx.est_tokens(msgs, None, 3.0), info)
        assert msgs[0]["content"] == hist[0]["content"] and msgs[1]["content"].startswith("ISSUE ")
        # every tool message still answers a tool call that is present, and vice versa
        ids = [tc["id"] for m in msgs for tc in m.get("tool_calls", [])]
        assert ids == [m["tool_call_id"] for m in msgs if m["role"] == "tool"], info
        assert all(not k.startswith("_") for m in msgs for k in rx.wire(m))
        return msgs, info

    _, info = check(100_000)
    assert info == {"elided_outputs": 0, "dropped_turns": 0, "hard_cut": False}
    msgs, info = check(6000)
    assert info["elided_outputs"] > 0 and info["dropped_turns"] == 0 and msgs[-1]["content"] == "x" * 3000
    msgs, info = check(1900)
    assert info["dropped_turns"] > 0 and "f0.py" in msgs[1]["content"] and msgs[-1]["content"] == "x" * 3000
    msgs, info = check(900)
    assert info["hard_cut"] and len(msgs[-1]["content"]) < 3000
    assert json.dumps(hist) == before  # the full history is never modified


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        repo = make_repo(Path(d).resolve())
        test_tools(repo, None)
        print("ok  tools (Python grep fallback)")
        rg = rx.find_rg(sys.argv[1] if len(sys.argv) > 1 else None)
        if rg:
            test_tools(repo, rg)
            print(f"ok  tools (ripgrep: {rg})")
        else:
            print("--  ripgrep not found; the rg backend was NOT tested")
        test_regions(repo)
        print("ok  region normalisation")
    test_parsing()
    print("ok  plain-text tool-call parsing")
    test_fit()
    print("ok  context fitting")


if __name__ == "__main__":
    main()

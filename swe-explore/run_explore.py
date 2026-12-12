#!/usr/bin/env python3
"""SWE-Explore explorer: an agent loop over an OpenAI-compatible chat-completions endpoint.

For each instance the model gets the issue and five read-only tools sandboxed to
the repository checkout (grep, list_dir, find_files, read_file, submit). It must
end by submitting a ranked list of code regions (file + inclusive line range).

Outputs under --out:
    predictions.jsonl            one row per instance, appended as each one finishes
    transcripts/<instance>.json  every message, every request's usage/timings
    run_config.json              the arguments of the run

Stdlib only. Nothing here ever writes inside a repository checkout.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from explore_common import (DEFAULT_DATA, DEFAULT_REPOS, DEFAULT_TOP_K, HERE, SandboxError, load_instance_list,
                            load_instance_table, normalize_regions, read_lines, resolve_in_repo)

HARNESS_VERSION = "1"

# ----------------------------------------------------------------------------
# Prompts. The wording follows the official explorers (explorers/claude_code.py
# EXPLORE_PROMPT and explorers/mini_swe_agent_explorer.py): find the files and
# line ranges most relevant to the issue, focus on the root cause, change
# nothing, return at most top_k regions ordered by relevance. Like the official
# prompts it does not mention the 500-line budget of the rank metrics.
# ----------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a code-exploration specialist. Explore the repository to find the source files and line ranges most relevant to understanding and fixing the given issue. Focus on finding the ROOT CAUSE, not just symptom locations. Do NOT try to fix the issue or modify anything.

You have read-only tools: grep (regex search), find_files (glob), list_dir, read_file (at most {read_max_lines} lines per call). All paths are relative to the repository root. Tool output is truncated, so search narrowly and read specific line ranges rather than whole files.

When you have identified the relevant code, call submit with at most {top_k} regions ordered from most to least relevant. Each region is a repository-relative file path and an inclusive, 1-based line range.

You have at most {max_turns} turns (one response = one turn). Call exactly one tool per turn unless calls are independent. Submit before you run out."""

TEXT_MODE_SUFFIX = """

You cannot use native function calling. To call a tool, reply with exactly one JSON object in a ```json code block and nothing after it:

```json
{{"name": "<tool name>", "arguments": {{...}}}}
```

Tools (JSON schema of each tool's arguments):
{tool_docs}"""

USER_PROMPT = """ISSUE:
{issue}

Explore the repository (you start at its root) to find the {top_k} most relevant code regions, then call submit."""

FORCE_SUBMIT_PROMPT = ("You are out of turns. Do not explore any further. Call submit now with your best ranked list of "
                       "at most {top_k} regions (path, start_line, end_line), most relevant first.")

NUDGE_PROMPT = ("Your reply contained no tool call. Call one of the tools (grep, find_files, list_dir, read_file) "
                "to continue, or call submit with your ranked regions.")


def tool_schemas(top_k: int, read_max_lines: int) -> list[dict]:
    def fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}

    return [
        fn("grep", "Search file contents with a regular expression (ripgrep syntax). Returns path:line:text matches.",
           {"pattern": {"type": "string", "description": "Regular expression."},
            "glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py' or 'src/**/*.go'."},
            "path": {"type": "string", "description": "Directory or file to search in. Default: repository root."},
            "ignore_case": {"type": "boolean", "description": "Case-insensitive search. Default false."}},
           ["pattern"]),
        fn("find_files", "Find files by glob on their repository-relative path, e.g. '**/test_*.py' or '*.md'.",
           {"pattern": {"type": "string", "description": "Glob. Without a '/', it matches file names in any directory."},
            "path": {"type": "string", "description": "Directory to search in. Default: repository root."}},
           ["pattern"]),
        fn("list_dir", "List the entries of a directory (directories end with '/').",
           {"path": {"type": "string", "description": "Directory. Default: repository root."}},
           []),
        fn("read_file", f"Read a line range of a file with line numbers. At most {read_max_lines} lines per call.",
           {"path": {"type": "string"},
            "start_line": {"type": "integer", "description": "First line, 1-based. Default 1."},
            "end_line": {"type": "integer", "description": f"Last line, inclusive. Default start_line+{read_max_lines - 1}."}},
           ["path"]),
        fn("submit", f"End the exploration with the final ranked list of at most {top_k} relevant code regions, "
                     "most relevant first.",
           {"regions": {"type": "array", "description": "Ranked regions, most relevant first.", "items": {
               "type": "object",
               "properties": {"path": {"type": "string", "description": "Repository-relative file path."},
                              "start_line": {"type": "integer", "description": "First line, 1-based."},
                              "end_line": {"type": "integer", "description": "Last line, inclusive."}},
               "required": ["path", "start_line", "end_line"]}}},
           ["regions"]),
    ]


TOOL_NAMES = ("grep", "find_files", "list_dir", "read_file", "submit")

# ----------------------------------------------------------------------------
# Tools: read-only, sandboxed to the checkout
# ----------------------------------------------------------------------------


class ToolError(Exception):
    pass


def clip_text(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    note = f"\n[... output truncated: {len(text) - cap} more characters]"
    return text[:max(0, cap - len(note))] + note


def glob_to_regex(pattern: str) -> re.Pattern:
    """Gitignore-style glob on a relative path: ** crosses directories, * and ? do not, {a,b} alternates."""
    pattern = pattern.strip().lstrip("/")
    while pattern.startswith("./"):
        pattern = pattern[2:]
    if "/" not in pattern:
        pattern = "**/" + pattern
    out, i, depth = [], 0, 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "{":
            out.append("(?:")
            depth += 1
        elif c == "}" and depth:
            out.append(")")
            depth -= 1
        elif c == "," and depth:
            out.append("|")
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1:j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    out.append(")" * depth)
    return re.compile("^" + "".join(out) + "$")


SKIP_DIRS = {".git"}


class RepoTools:
    def __init__(self, root: Path, *, rg_path: str | None, output_chars: int, read_max_lines: int,
                 grep_max_lines: int = 60, list_max: int = 200, timeout: int = 30) -> None:
        self.root = root.resolve()
        self.rg_path = rg_path
        self.output_chars = output_chars
        self.read_max_lines = read_max_lines
        self.grep_max_lines = grep_max_lines
        self.list_max = list_max
        self.timeout = timeout

    # -- helpers ------------------------------------------------------------
    def _resolve(self, rel: Any) -> Path:
        if rel is None or rel == "":
            rel = "."
        if not isinstance(rel, str):
            raise ToolError("path must be a string")
        try:
            return resolve_in_repo(self.root, rel)
        except SandboxError as exc:
            raise ToolError(str(exc)) from None

    def _rel(self, p: Path) -> str:
        return "." if p == self.root else p.relative_to(self.root).as_posix()

    def _walk(self, base: Path):
        """Files under base as sorted repository-relative paths; never follows directory symlinks."""
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                yield Path(dirpath) / name

    # -- tools --------------------------------------------------------------
    def list_dir(self, path: Any = ".") -> str:
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(f"not a directory: {path}")
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in d.iterdir() if e.name not in SKIP_DIRS)
        shown = entries[:self.list_max]
        text = f"{self._rel(d)}/ ({len(entries)} entries)\n" + "\n".join(shown)
        if len(entries) > len(shown):
            text += f"\n[... {len(entries) - len(shown)} more entries not shown]"
        return text

    def find_files(self, pattern: Any, path: Any = ".") -> str:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ToolError("pattern is required")
        base = self._resolve(path)
        if not base.is_dir():
            raise ToolError(f"not a directory: {path}")
        rx = glob_to_regex(pattern)
        hits = []
        for f in self._walk(base):
            rel = f.relative_to(self.root).as_posix()
            # A pattern is matched against the path from the repository root and from `path`.
            if rx.match(rel) or (base != self.root and rx.match(f.relative_to(base).as_posix())):
                hits.append(rel)
        total = len(hits)
        hits = sorted(hits)[:self.list_max]
        if not hits:
            return f"no files match {pattern!r}"
        text = "\n".join(hits)
        if total > len(hits):
            text += f"\n[... {total - len(hits)} more files not shown; narrow the pattern]"
        return text

    def read_file(self, path: Any, start_line: Any = None, end_line: Any = None) -> str:
        f = self._resolve(path)
        if f.is_dir():
            raise ToolError(f"{path} is a directory; use list_dir")
        if not f.is_file():
            raise ToolError(f"no such file: {path}")
        with f.open("rb") as fh:
            if b"\0" in fh.read(4096):
                raise ToolError(f"{path} is a binary file")
        lines = read_lines(f)
        n = len(lines)
        try:
            start = 1 if start_line in (None, "") else int(start_line)
            end = start + self.read_max_lines - 1 if end_line in (None, "", -1) else int(end_line)
        except (TypeError, ValueError):
            raise ToolError("start_line and end_line must be integers") from None
        start = max(1, start)
        if start > n:
            raise ToolError(f"start_line {start} is past the end of the file ({n} lines)")
        end = min(n, max(start, end), start + self.read_max_lines - 1)
        header = f"{self._rel(f)} ({n} lines)"
        body: list[str] = []
        used = len(header) + 120  # room for the header and the closing note
        last = start - 1
        for i in range(start, end + 1):
            row = f"{i}\t{lines[i - 1][:400]}"
            if used + len(row) + 1 > self.output_chars and body:
                break
            body.append(row)
            used += len(row) + 1
            last = i
        note = ""
        if last < end or (end_line not in (None, "", -1) and last < min(n, int(end_line))):
            note = f"\n[showing lines {start}-{last}; continue with start_line={last + 1}]"
        elif last < n:
            note = f"\n[lines {start}-{last} of {n}]"
        return header + "\n" + "\n".join(body) + note

    def grep(self, pattern: Any, glob: Any = None, path: Any = ".", ignore_case: Any = False) -> str:
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern is required")
        if glob is not None and not isinstance(glob, str):
            raise ToolError("glob must be a string")
        target = self._resolve(path)
        if not target.exists():
            raise ToolError(f"no such path: {path}")
        ignore_case = ignore_case is True or str(ignore_case).lower() == "true"
        if self.rg_path:
            lines, more = self._grep_rg(pattern, glob or None, target, ignore_case)
        else:
            lines, more = self._grep_py(pattern, glob or None, target, ignore_case)
        if not lines:
            return "no matches"
        text = "\n".join(lines)
        if more:
            text += f"\n[... more matches not shown; narrow the pattern, glob or path]"
        return text

    def _grep_rg(self, pattern: str, glob: str | None, target: Path, ignore_case: bool) -> tuple[list[str], bool]:
        # Arguments are passed as a list, the pattern after -e and the path after --, so nothing the
        # model writes is ever read as an option. --no-config keeps the user's ripgreprc out.
        cmd = [self.rg_path, "--no-config", "--line-number", "--no-heading", "--with-filename", "--color", "never",
               "--no-messages", "--no-ignore", "--hidden", "--glob", "!.git/", "--sort", "path",
               "--max-columns", "240", "--max-columns-preview"]
        if ignore_case:
            cmd.append("--ignore-case")
        if glob:
            cmd += ["--glob", glob]
        cmd += ["-e", pattern, "--", self._rel(target)]
        # Output is read only as far as it will be shown, then ripgrep is stopped: a pattern that
        # matches a million lines costs no more than one that matches sixty.
        proc = subprocess.Popen(cmd, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env={"PATH": os.environ.get("PATH", "")})
        timed_out = threading.Event()

        def kill() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(self.timeout, kill)
        timer.start()
        out: list[str] = []
        more = False
        try:
            for raw in proc.stdout:
                if len(out) >= self.grep_max_lines:
                    more = True
                    proc.kill()
                    break
                line = raw.decode("utf-8", "replace").rstrip("\n")
                out.append(line[2:] if line.startswith("./") else line)
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            code = proc.wait()
        finally:
            timer.cancel()
            proc.stdout.close()
            proc.stderr.close()
        if timed_out.is_set():
            raise ToolError(f"search timed out after {self.timeout}s; narrow the pattern, glob or path")
        if not more and code not in (0, 1):
            raise ToolError(clip_text(err or f"ripgrep exit {code}", 600))
        return out, more

    def _grep_py(self, pattern: str, glob: str | None, target: Path, ignore_case: bool) -> tuple[list[str], bool]:
        """Fallback when ripgrep is not installed: Python `re`, same output shape."""
        try:
            rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from None
        grx = glob_to_regex(glob) if glob else None
        files = [target] if target.is_file() else self._walk(target)
        out: list[str] = []
        deadline = time.monotonic() + self.timeout
        for f in files:
            if time.monotonic() > deadline:
                raise ToolError(f"search timed out after {self.timeout}s; narrow the pattern, glob or path")
            rel = f.relative_to(self.root).as_posix()
            if grx and not grx.match(rel):
                continue
            try:
                if f.is_symlink() or not f.is_file() or f.stat().st_size > 4_000_000:
                    continue
                data = f.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:4096]:
                continue
            for i, line in enumerate(data.decode("utf-8", "replace").split("\n"), 1):
                if rx.search(line):
                    if len(out) >= self.grep_max_lines:
                        return out, True
                    out.append(f"{rel}:{i}:{line.rstrip()[:240]}")
        return out, False

    def call(self, name: str, args: dict) -> str:
        fn = {"grep": self.grep, "find_files": self.find_files, "list_dir": self.list_dir,
              "read_file": self.read_file}.get(name)
        if fn is None:
            raise ToolError(f"unknown tool {name!r}; available: {', '.join(TOOL_NAMES)}")
        allowed = {"grep": {"pattern", "glob", "path", "ignore_case"}, "find_files": {"pattern", "path"},
                   "list_dir": {"path"}, "read_file": {"path", "start_line", "end_line"}}[name]
        try:
            return clip_text(fn(**{k: v for k, v in args.items() if k in allowed}), self.output_chars)
        except TypeError as exc:
            raise ToolError(f"bad arguments for {name}: {exc}") from None


# ----------------------------------------------------------------------------
# Reading the model's reply
# ----------------------------------------------------------------------------

_THINK = re.compile(r"<think>.*?</think>", re.S)
_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_REGION_LINE = re.compile(r"^\s*(?:[-*]|\d+[.)])?\s*`?([\w./@+-]+\.[\w+-]+)`?\s*:\s*L?(\d+)\s*[-–]\s*L?(\d+)", re.M)


def _json_values(text: str) -> list[Any]:
    """Every top-level JSON object or array embedded in free text, in order."""
    dec = json.JSONDecoder()
    out, i = [], 0
    while i < len(text):
        if text[i] in "{[":
            try:
                val, end = dec.raw_decode(text, i)
            except ValueError:
                i += 1
                continue
            out.append(val)
            i = end
        else:
            i += 1
    return out


def _as_call(val: Any) -> tuple[str, dict] | None:
    """A decoded JSON value that reads as a tool call, as (name, arguments)."""
    if isinstance(val, list):
        if val and all(isinstance(x, dict) and ("path" in x or "file" in x) for x in val):
            return "submit", {"regions": val}
        return None
    if not isinstance(val, dict):
        return None
    if isinstance(val.get("function"), dict):  # {"type": "function", "function": {"name", "arguments"}}
        val = val["function"]
    name = val.get("name") or val.get("tool") or val.get("tool_name") or val.get("action")
    if isinstance(name, str) and name in TOOL_NAMES:
        args = val.get("arguments", val.get("parameters", val.get("args", val.get("input"))))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if args is None:
            args = {k: v for k, v in val.items() if k not in ("name", "tool", "tool_name", "action")}
        if isinstance(args, list) and name == "submit":
            args = {"regions": args}
        return (name, args) if isinstance(args, dict) else None
    if isinstance(val.get("regions"), list):
        return "submit", {"regions": val["regions"]}
    return None


def parse_text_actions(content: str, *, final: bool) -> list[tuple[str, dict]]:
    """Tool calls written as plain text: <tool_call> tags, JSON blocks, or the official RELEVANT_FILES list.

    `final` is the forced-submit turn, where a bare list of path:start-end lines is taken as the answer.
    """
    text = _THINK.sub("", content or "")
    calls: list[tuple[str, dict]] = []
    for block in _TOOL_CALL_TAG.findall(text):
        for val in _json_values(block):
            call = _as_call(val)
            if call:
                calls.append(call)
    if not calls:
        for val in _json_values(text):
            call = _as_call(val)
            if call:
                calls.append(call)
    if not calls and ("RELEVANT_FILES" in text or final):
        tail = text.split("RELEVANT_FILES", 1)[1] if "RELEVANT_FILES" in text else text
        regions = [{"path": p, "start_line": int(s), "end_line": int(e)} for p, s, e in _REGION_LINE.findall(tail)]
        if regions:
            calls.append(("submit", {"regions": regions}))
    return calls


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------


class ContextOverflow(Exception):
    pass


class RequestFailed(Exception):
    pass


_OVERFLOW_HINTS = ("context", "n_ctx", "too long", "too many tokens", "maximum length", "exceeds the available")


def chat_request(args: argparse.Namespace, payload: dict) -> tuple[dict, float]:
    """POST /chat/completions with retries. Returns (response json, seconds of the successful attempt)."""
    url = args.base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"}
    last = ""
    for attempt in range(args.retries + 1):
        if attempt:
            delay = min(120, args.retry_backoff * 3 ** (attempt - 1))
            log(f"    retry {attempt}/{args.retries} in {delay:.0f}s: {last}")
            time.sleep(delay)
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=args.request_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            if not isinstance(data, dict) or not data.get("choices"):
                err = data.get("error") if isinstance(data, dict) else None
                last = f"no choices in response: {json.dumps(err or data)[:300]}"
                if err and any(h in json.dumps(err).lower() for h in _OVERFLOW_HINTS):
                    raise ContextOverflow(last)
                continue
            return data, time.monotonic() - t0
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:600]
            last = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 413, 422) and any(h in detail.lower() for h in _OVERFLOW_HINTS):
                raise ContextOverflow(last) from None
            if exc.code in (408, 409, 425, 429) or exc.code >= 500:
                continue
            raise RequestFailed(last) from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
            continue
    raise RequestFailed(f"gave up after {args.retries + 1} attempts: {last}")


# ----------------------------------------------------------------------------
# Fitting the conversation into the context budget
# ----------------------------------------------------------------------------

ELIDED = "[output elided to fit the context window; run the call again if you still need it]"


def wire(msg: dict) -> dict:
    """The message as sent: without the harness's own bookkeeping keys."""
    return {k: v for k, v in msg.items() if not k.startswith("_")}


def est_tokens(messages: list[dict], tools: list[dict] | None, chars_per_token: float) -> int:
    chars = sum(len(json.dumps(wire(m), ensure_ascii=False)) + 8 for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / chars_per_token) + 16


def fit_messages(history: list[dict], tools: list[dict] | None, budget: int, cpt: float) -> tuple[list[dict], dict]:
    """A copy of the conversation that fits `budget` prompt tokens (estimated).

    history[0] is the system message and history[1] the issue; both are always kept.
    Oldest first:  1. tool outputs are replaced by a one-line stub (the call stays visible);
                   2. whole turns (an assistant message and its tool results) are dropped, and the
                      issue message gets a note naming the files those turns had read;
                   3. as a last resort the newest tool outputs and then the issue are cut.
    """
    msgs = [dict(m) for m in history]
    info = {"elided_outputs": 0, "dropped_turns": 0, "hard_cut": False}
    if est_tokens(msgs, tools, cpt) <= budget:
        return msgs, info

    result_idx = [i for i, m in enumerate(msgs) if m.get("_kind") == "tool_result"]
    for i in result_idx[:-1]:  # the newest tool output stays whole
        if est_tokens(msgs, tools, cpt) <= budget:
            return msgs, info
        if msgs[i]["content"] != ELIDED:
            keep_prefix = "Tool result" if msgs[i]["role"] == "user" else ""
            msgs[i]["content"] = (keep_prefix + " " + ELIDED).strip()
            info["elided_outputs"] += 1

    def turn_starts() -> list[int]:
        return [i for i, m in enumerate(msgs) if i >= 2 and m["role"] == "assistant"]

    files_seen: list[str] = []
    base_issue = msgs[1]["content"]
    while est_tokens(msgs, tools, cpt) > budget:
        starts = turn_starts()
        if len(starts) <= 1:
            break
        for m in msgs[starts[0]:starts[1]]:
            for p in m.get("_paths", []):
                if p not in files_seen:
                    files_seen.append(p)
        del msgs[starts[0]:starts[1]]
        info["dropped_turns"] += 1
        note = f"\n\n[Note: your {info['dropped_turns']} earliest exploration steps were removed to fit the context window."
        if files_seen:
            note += " Files you had already looked at: " + ", ".join(files_seen[-20:]) + "."
        msgs[1]["content"] = base_issue + note + "]"

    if est_tokens(msgs, tools, cpt) > budget:
        info["hard_cut"] = True
        for m in reversed(msgs[2:]):
            over = est_tokens(msgs, tools, cpt) - budget
            if over <= 0:
                break
            if isinstance(m.get("content"), str) and len(m["content"]) > 400:
                m["content"] = clip_text(m["content"], max(400, len(m["content"]) - int(over * cpt) - 200))
        over = est_tokens(msgs, tools, cpt) - budget
        if over > 0:
            msgs[1]["content"] = clip_text(msgs[1]["content"], max(1000, len(msgs[1]["content"]) - int(over * cpt) - 200))
    return msgs, info


# ----------------------------------------------------------------------------
# One instance
# ----------------------------------------------------------------------------


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def add_usage(total: dict, usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    for k, v in usage.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and "per_" not in k:  # rates do not add up
            total[k] = total.get(k, 0) + v


def normalize_tool_calls(raw: Any) -> list[dict]:
    calls = []
    for i, tc in enumerate(raw or []):
        fn = (tc or {}).get("function") or {}
        arguments = fn.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {})
        name = str(fn.get("name") or "").split(".")[-1]  # some templates emit "functions.grep"
        calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                      "function": {"name": name, "arguments": arguments}})
    return calls


def run_instance(inst: dict, repo_root: Path, args: argparse.Namespace) -> tuple[dict, dict]:
    """Returns (prediction row, transcript)."""
    t_start = time.monotonic()
    text_mode = args.tool_mode == "text"
    schemas = tool_schemas(args.top_k, args.read_max_lines)
    tools = RepoTools(repo_root, rg_path=args.rg_path, output_chars=args.tool_output_chars,
                      read_max_lines=args.read_max_lines)

    system = SYSTEM_PROMPT.format(top_k=args.top_k, max_turns=args.max_turns, read_max_lines=args.read_max_lines)
    if args.focused_search:
        system += """

Aim to submit in about six turns. Use more when needed to verify the root cause.
Start with a distinctive symbol from the issue. Scope grep to likely source paths.
Read targeted ranges of 30-50 lines around matches. Group independent lookups in one turn.
Include all relevant implementation regions you found, including related callers and definitions.
Keep reasoning brief and omit narration."""
    if text_mode:
        docs = "\n".join(f"- {s['function']['name']}: {s['function']['description']} "
                         f"arguments: {json.dumps(s['function']['parameters']['properties'])}" for s in schemas)
        system += TEXT_MODE_SUFFIX.format(tool_docs=docs)
    issue = clip_text(inst["problem_statement"], args.issue_max_chars)
    history: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": USER_PROMPT.format(issue=issue, top_k=args.top_k)},
    ]
    requests: list[dict] = []
    usage_total: dict = {}
    timings_total: dict = {}
    state = {"cpt": args.chars_per_token, "budget_scale": 1.0, "idle_turns": 0}
    counters = {"tool_calls": 0, "tool_errors": 0, "text_fallback_turns": 0, "nudges": 0,
                "elided_outputs": 0, "dropped_turns": 0}
    submitted: dict | None = None  # {"raw": [...], "source": ...}
    submit_rejections = 0

    def ask(turn: int, tool_list: list[dict] | None, tool_choice: Any, final: bool) -> dict:
        """One model response, with the conversation trimmed to the budget."""
        prompt_budget = int((args.ctx_budget_tokens - args.max_tokens_per_turn) * state["budget_scale"])
        for _shrink in range(5):
            sent, fit = fit_messages(history, tool_list, prompt_budget, state["cpt"])
            payload: dict = {"model": args.model, "messages": [wire(m) for m in sent],
                             "max_tokens": args.max_tokens_per_turn, "temperature": args.temperature,
                             "stream": False}
            if args.seed is not None:
                payload["seed"] = args.seed
            if tool_list:
                payload["tools"] = tool_list
                if tool_choice is not None:
                    payload["tool_choice"] = tool_choice
            payload.update(args.extra_body)
            est = est_tokens(sent, tool_list, state["cpt"])
            try:
                data, latency = chat_request(args, payload)
            except ContextOverflow as exc:
                state["budget_scale"] *= 0.8
                prompt_budget = int(prompt_budget * 0.8)
                log(f"    context overflow reported by the server; prompt budget -> {prompt_budget} tokens ({exc})")
                requests.append({"turn": turn, "error": f"context overflow: {exc}"[:400]})
                continue
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
            timings = data.get("timings") if isinstance(data.get("timings"), dict) else None
            add_usage(usage_total, usage)
            add_usage(timings_total, timings)
            if usage and usage.get("prompt_tokens"):
                # Calibrate the estimator on what the server actually counted, leaning conservative.
                # An implausible ratio (a server counting only uncached tokens) is ignored.
                observed = est * state["cpt"] / usage["prompt_tokens"]
                if observed <= 7.0:
                    state["cpt"] = max(1.5, min(4.5, min(state["cpt"], observed) * 0.5 + observed * 0.5))
            counters["elided_outputs"] = max(counters["elided_outputs"], fit["elided_outputs"])
            counters["dropped_turns"] = max(counters["dropped_turns"], fit["dropped_turns"])
            choice = data["choices"][0] or {}
            requests.append({"turn": turn, "final": final, "latency_s": round(latency, 3),
                             "messages_sent": len(sent), "est_prompt_tokens": est, "fit": fit,
                             "finish_reason": choice.get("finish_reason"), "usage": usage, "timings": timings})
            return choice.get("message") or {}
        raise RequestFailed("the server kept reporting a context overflow")

    def handle(message: dict, turn: int, final: bool) -> bool:
        """Append the reply and run its tool calls. True once a submission is accepted."""
        nonlocal submitted, submit_rejections
        content = message.get("content")
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = content or ""
        native = normalize_tool_calls(message.get("tool_calls"))
        if text_mode and native:
            # A server that returns tool_calls although none were offered: read them as the text
            # protocol would have carried them, so the conversation stays plain text.
            content = "\n".join([_TOOL_CALL_TAG.sub("", content).strip()] + [
                "<tool_call>" + json.dumps({"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
                + "</tool_call>" for tc in native]).strip()
            native = []
        assistant: dict = {"role": "assistant", "content": content, "_turn": turn}
        if "<think>" in content:
            # Inline reasoning is kept in the transcript but not paid for again on every later turn.
            assistant["_raw_content"] = content
            assistant["content"] = _THINK.sub("", content).strip()
        for key in ("reasoning_content", "reasoning"):
            if message.get(key):
                assistant["_" + key] = message[key]  # kept in the transcript, never sent back
        if native:
            assistant["tool_calls"] = native
            calls = []
            for tc in native:
                try:
                    a = json.loads(tc["function"]["arguments"] or "{}")
                    calls.append((tc["function"]["name"], a if isinstance(a, dict) else None, tc["id"]))
                except ValueError:
                    calls.append((tc["function"]["name"], None, tc["id"]))
        else:
            parsed = parse_text_actions(content, final=final)
            calls = [(n, a, None) for n, a in parsed]
            if parsed and not text_mode:
                counters["text_fallback_turns"] += 1
        history.append(assistant)

        state["idle_turns"] = 0 if calls else state["idle_turns"] + 1
        if not calls:
            if not final:
                counters["nudges"] += 1
                history.append({"role": "user", "content": NUDGE_PROMPT, "_kind": "nudge"})
            return False

        done = False
        paths: list[str] = []
        left = args.max_turns - turn
        for n, (name, a, call_id) in enumerate(calls[:args.max_tool_calls_per_turn]):
            counters["tool_calls"] += 1
            if a is None:
                result, ok = "error: the tool arguments were not a valid JSON object", False
            elif name == "submit":
                regions, dropped = normalize_regions(a.get("regions", a), repo_root, args.top_k)
                if regions or final or left <= 0 or submit_rejections >= 2:
                    submitted = {"raw": a.get("regions", a), "regions": regions, "dropped": dropped,
                                 "source": "native" if call_id else "text"}
                    result, ok, done = "submission recorded", True, True
                else:
                    submit_rejections += 1
                    why = "; ".join(f"{d['region']}: {d['reason']}" for d in dropped[:5]) or "the list was empty"
                    result, ok = (f"error: no valid region in the submission ({why}). Paths must be existing files "
                                  "relative to the repository root. Submit again."), False
            else:
                try:
                    result, ok = tools.call(name, a), True
                    if name == "read_file" and isinstance(a.get("path"), str):
                        paths.append(a["path"])
                except ToolError as exc:
                    result, ok = f"error: {exc}", False
                except Exception as exc:  # noqa: BLE001 - a tool bug must not end the run
                    result, ok = f"error: {type(exc).__name__}: {exc}", False
            if not ok:
                counters["tool_errors"] += 1
            if n == min(len(calls), args.max_tool_calls_per_turn) - 1 and not done and not final:
                result += f"\n[turn {turn}/{args.max_turns} used" + (
                    "; call submit now]" if left <= 1 else f"; {left} left]")
            if call_id:
                history.append({"role": "tool", "tool_call_id": call_id, "content": result,
                                "_kind": "tool_result", "_tool": name, "_ok": ok, "_paths": paths})
            else:
                history.append({"role": "user", "content": f"Tool result ({name}):\n{result}",
                                "_kind": "tool_result", "_tool": name, "_ok": ok, "_paths": paths})
            if done:
                break
        for name, _a, call_id in calls[args.max_tool_calls_per_turn:]:
            if call_id:  # every native tool call needs an answer, or the next request is malformed
                history.append({"role": "tool", "tool_call_id": call_id, "_kind": "tool_result", "_tool": name,
                                "content": f"error: only {args.max_tool_calls_per_turn} tool calls run per turn"})
        if done:  # likewise for calls that came after an accepted submit
            answered = {m.get("tool_call_id") for m in history if m.get("role") == "tool"}
            for name, _a, call_id in calls:
                if call_id and call_id not in answered:
                    history.append({"role": "tool", "tool_call_id": call_id, "_kind": "tool_result", "_tool": name,
                                    "content": "not run: the exploration ended with submit"})
        return done

    status = "no_submission"
    error = None
    turns = 0
    stop_reason = "max_turns"
    try:
        for turn in range(1, args.max_turns + 1):
            if args.max_wall_s and time.monotonic() - t_start > args.max_wall_s:
                stop_reason = "max_wall_s"
                break
            if state["idle_turns"] >= 3:  # three replies in a row without any tool call
                stop_reason = "no_tool_calls"
                break
            message = ask(turn, None if text_mode else schemas, None if text_mode else "auto", final=False)
            turns += 1
            if handle(message, turn, final=False):
                status = "submitted"
                stop_reason = "submit"
                break

        if submitted is None:
            # Forced final turn: only submit is offered. Servers differ in which tool_choice they take.
            history.append({"role": "user", "content": FORCE_SUBMIT_PROMPT.format(top_k=args.top_k),
                            "_kind": "force_submit"})
            submit_only = [s for s in schemas if s["function"]["name"] == "submit"]
            choices: list[Any] = [None] if text_mode else [
                {"type": "function", "function": {"name": "submit"}}, "required", "auto"]
            for n, tool_choice in enumerate(choices):
                try:
                    message = ask(turns + 1, None if text_mode else submit_only, tool_choice, final=True)
                except RequestFailed as exc:
                    if n + 1 < len(choices) and "HTTP 4" in str(exc):
                        requests.append({"turn": turns + 1, "error": f"tool_choice {tool_choice!r} refused: {exc}"[:300]})
                        continue
                    raise
                turns += 1
                if handle(message, turns, final=True):
                    status = "forced_submit"
                break
    except (RequestFailed, ContextOverflow) as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - nothing an instance does may stop the run
        status, error = "error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    regions = submitted["regions"] if submitted else []
    row = {
        "instance_id": inst["instance_id"],
        "model": args.model,
        "dataset": inst.get("dataset"),
        "language": inst.get("language"),
        "status": status,
        "stop_reason": stop_reason,
        "regions": regions,
        "raw_regions": submitted["raw"] if submitted else None,
        "dropped_regions": submitted["dropped"] if submitted else [],
        "submit_source": submitted["source"] if submitted else None,
        "turns": turns,
        "requests": len([r for r in requests if "error" not in r]),
        "wall_time_s": round(time.monotonic() - t_start, 3),
        "usage": usage_total,
        "timings": timings_total,
        **counters,
        "error": error,
        "harness_version": HARNESS_VERSION,
    }
    transcript = {"instance_id": inst["instance_id"], "model": args.model, "repo": inst.get("repo"),
                  "base_commit": inst.get("base_commit"), "prediction": row, "requests": requests,
                  "messages": history}
    return row, transcript


# ----------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------


def find_rg(explicit: str | None) -> str | None:
    if explicit:
        if explicit.lower() == "none":
            return None
        if not (os.path.isfile(explicit) and os.access(explicit, os.X_OK)):
            raise SystemExit(f"--rg-path {explicit}: not an executable file")
        return explicit
    return shutil.which("rg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8765/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    ap.add_argument("--instances", type=Path, default=HERE / "subset.json")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="directory holding instances.jsonl")
    ap.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="regions kept from a submission (paper: 5)")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-tokens-per-turn", type=int, default=2048)
    ap.add_argument("--ctx-budget-tokens", type=int, default=28000,
                    help="prompt + completion tokens per request; the conversation is trimmed to fit")
    ap.add_argument("--chars-per-token", type=float, default=3.0,
                    help="initial estimate; recalibrated from the server's usage after every request")
    ap.add_argument("--focused-search", action="store_true",
                    help="prompt for targeted reads and grouped searches without changing the turn limit")
    ap.add_argument("--tool-output-chars", type=int, default=6000)
    ap.add_argument("--read-max-lines", type=int, default=150)
    ap.add_argument("--issue-max-chars", type=int, default=16000)
    ap.add_argument("--max-tool-calls-per-turn", type=int, default=4)
    ap.add_argument("--tool-mode", choices=("native", "text"), default="native",
                    help="native: OpenAI tools/tool_calls (plain-text JSON is still understood); "
                         "text: tools described in the prompt, for servers without tool calling")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--extra-body", type=json.loads, default={},
                    help="JSON object merged into every request, for server-specific fields")
    ap.add_argument("--request-timeout", type=float, default=1800.0, help="seconds per request")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-backoff", type=float, default=5.0, help="first retry delay in seconds, tripled each time")
    ap.add_argument("--max-wall-s", type=float, default=0.0,
                    help="per instance: past this, stop exploring and force the submit turn (0 = no limit)")
    ap.add_argument("--rg-path", default=None, help="ripgrep binary (default: rg on PATH; 'none' = Python fallback)")
    ap.add_argument("--max-consecutive-errors", type=int, default=5,
                    help="stop the run after this many instances in a row end in an error (a dead server); 0 = never")
    ap.add_argument("--resume", action="store_true", help="skip instances already in predictions.jsonl (errors are retried)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N instances")
    ap.add_argument("--only", nargs="*", default=None, help="only these instance ids")
    args = ap.parse_args()
    if not isinstance(args.extra_body, dict):
        raise SystemExit("--extra-body must be a JSON object")
    if args.ctx_budget_tokens - args.max_tokens_per_turn < 2000:
        raise SystemExit("--ctx-budget-tokens leaves under 2000 tokens of prompt after --max-tokens-per-turn")

    args.rg_path = find_rg(args.rg_path)
    log(f"grep backend: {args.rg_path or 'Python re fallback (ripgrep not found)'}")

    table = load_instance_table(args.data)
    wanted = load_instance_list(args.instances)
    if args.only:
        wanted = [w for w in wanted if w["instance_id"] in set(args.only)]
    if args.limit:
        wanted = wanted[:args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "transcripts").mkdir(exist_ok=True)
    pred_path = args.out / "predictions.jsonl"
    done: set[str] = set()
    if pred_path.exists() and pred_path.stat().st_size:
        if not args.resume:
            raise SystemExit(f"{pred_path} exists; pass --resume to continue it or choose another --out")
        for line in pred_path.open():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut short by a crash
            if row.get("status") == "error":
                done.discard(row.get("instance_id"))
            else:
                done.add(row.get("instance_id"))
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "api_key"}
    config.update(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), harness_version=HARNESS_VERSION,
                  n_instances=len(wanted))
    with (args.out / "run_config.json").open("a") as f:
        f.write(json.dumps(config) + "\n")

    counts: dict[str, int] = {}
    errors_in_a_row = 0
    with pred_path.open("a") as out:
        for n, w in enumerate(wanted, 1):
            iid = w["instance_id"]
            if iid in done:
                log(f"[{n}/{len(wanted)}] {iid}: already done")
                continue
            inst = {**table.get(iid, {}), **w}
            repo_root = args.repos_dir / iid
            log(f"[{n}/{len(wanted)}] {iid}")
            try:
                if "problem_statement" not in inst:
                    raise RuntimeError(f"{iid} is not in {args.data / 'instances.jsonl'}")
                if not repo_root.is_dir():
                    raise RuntimeError(f"no checkout at {repo_root}; run fetch_subset_repos.py")
                row, transcript = run_instance(inst, repo_root, args)
            except KeyboardInterrupt:
                log("interrupted; finished instances are saved, rerun with --resume")
                raise SystemExit(130) from None
            except Exception as exc:  # noqa: BLE001
                row = {"instance_id": iid, "model": args.model, "dataset": inst.get("dataset"),
                       "language": inst.get("language"), "status": "error", "regions": [], "turns": 0,
                       "wall_time_s": 0.0, "usage": {}, "timings": {}, "error": f"{type(exc).__name__}: {exc}",
                       "harness_version": HARNESS_VERSION}
                transcript = {"instance_id": iid, "prediction": row, "traceback": traceback.format_exc()}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            (args.out / "transcripts" / f"{iid}.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=1))
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            errors_in_a_row = errors_in_a_row + 1 if row["status"] == "error" else 0
            log(f"    {row['status']}: {len(row['regions'])} regions, {row['turns']} turns, "
                f"{row['wall_time_s']:.0f}s, {row.get('usage', {}).get('total_tokens', 0)} tokens"
                + (f"  ERROR {row['error'].splitlines()[0][:200]}" if row.get("error") else ""))
            if args.max_consecutive_errors and errors_in_a_row >= args.max_consecutive_errors:
                log(f"stopping: {errors_in_a_row} instances in a row ended in an error. Results so far are saved; "
                    "fix the server and rerun with --resume (errors are retried).")
                raise SystemExit(2)
    log(f"done: {counts or 'nothing to do'} -> {pred_path}")


if __name__ == "__main__":
    main()

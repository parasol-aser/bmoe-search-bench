#!/usr/bin/env python3
"""A scripted stand-in for an OpenAI-compatible server, to test run_explore.py without a model.

It keeps one step counter per conversation (keyed by the issue message) and
plays one of five scripts, assigned to conversations in the order they arrive:

  0 native     list_dir -> grep -> find_files -> read_file -> submit, as tool_calls
  1 text       the same steps written as ```json blocks in plain content (no tool_calls)
  2 stubborn   keeps reading and never submits: only the forced final turn gets an answer
  3 flaky      HTTP 500 once, one slow response, a sandbox escape, broken JSON arguments,
               an unknown tool, two calls in one turn, a submit with a bad path, then a good one
  4 official   one plain reply with no tool call, then the official RELEVANT_FILES text format

Every response carries `usage` and a llama.cpp-style `timings` object.

    python mock_openai_server.py --port 8799
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPTS = ["native", "text", "stubborn", "flaky", "official"]
STATE: dict[str, dict] = {}
ARGS: argparse.Namespace


def issue_word(messages: list[dict]) -> str:
    """An identifier-looking word from the issue, to grep for."""
    text = next((m["content"] for m in messages if m["role"] == "user"), "")
    words = re.findall(r"[A-Za-z_]{5,}", text.split("ISSUE:", 1)[-1])
    stop = {"ISSUE", "which", "should", "would", "there", "their", "about", "Explore", "relevant", "repository"}
    return next((w for w in words if w not in stop), "main")


def seen_paths(messages: list[dict]) -> list[str]:
    """File paths that tool output has shown so far."""
    paths: list[str] = []
    for m in messages:
        if m["role"] not in ("tool", "user") or not isinstance(m.get("content"), str):
            continue
        for line in m["content"].splitlines():
            hit = re.match(r"^([\w./@+-]+\.[A-Za-z0-9]+)(?::\d+:|$)", line.strip())
            if hit and "/" in hit.group(1) and hit.group(1) not in paths:
                paths.append(hit.group(1))
    return paths


def tool_call(name: str, arguments, call_id: str) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}


def regions_from(messages: list[dict]) -> list[dict]:
    paths = seen_paths(messages)[:3] or ["README.md"]
    return [{"path": p, "start_line": 1 + 10 * i, "end_line": 60 + 10 * i} for i, p in enumerate(paths)]


def reply(body: dict) -> tuple[int, dict]:
    messages = body["messages"]
    key = next((m["content"] for m in messages if m["role"] == "user"), "")[:400]
    st = STATE.setdefault(key, {"script": SCRIPTS[len(STATE) % len(SCRIPTS)], "step": 0, "failed": False})
    script, step = st["script"], st["step"]
    forced = isinstance(body.get("tool_choice"), dict) or "out of turns" in str(messages[-1].get("content")).lower()
    word = issue_word(messages)
    paths = seen_paths(messages)
    first = paths[0] if paths else "README.md"
    cid = f"call_{step}"

    def msg(content: str = "", calls: list[dict] | None = None) -> tuple[int, dict]:
        st["step"] += 1
        m: dict = {"role": "assistant", "content": content}
        if calls:
            m["tool_calls"] = calls
        return 200, m

    plan = [("list_dir", {"path": "."}), ("grep", {"pattern": word, "ignore_case": True}),
            ("find_files", {"pattern": "*.md"}), ("read_file", {"path": first, "start_line": 1, "end_line": 400}),
            ("submit", {"regions": regions_from(messages)})]

    if forced:
        regions = regions_from(messages)
        if body.get("tools"):
            return msg(calls=[tool_call("submit", {"regions": regions}, cid)])
        return msg(json.dumps({"name": "submit", "arguments": {"regions": regions}}))

    if script == "native":
        name, a = plan[min(step, 4)]
        return msg("Looking.", [tool_call(name, a, cid)])
    if script == "text":
        name, a = plan[min(step, 4)]
        if name == "submit":
            return msg("<think>enough</think>Final answer:\n```json\n" + json.dumps(a) + "\n```")
        return msg("I will call a tool.\n```json\n" + json.dumps({"name": name, "arguments": a}) + "\n```")
    if script == "stubborn":
        name, a = [plan[1], plan[3], plan[0]][step % 3]
        return msg(calls=[tool_call(name, a, cid)])
    if script == "flaky":
        if not st["failed"]:
            st["failed"] = True
            return 500, {"error": {"message": "mock: transient failure"}}
        if not st.get("slowed"):
            st["slowed"] = True
            time.sleep(ARGS.slow_s)  # longer than the client's timeout in the smoke test
            return 200, {"role": "assistant", "content": "too late"}  # the client has gone; step not advanced
        steps = [
            [tool_call("list_dir", {}, cid)],
            [tool_call("read_file", {"path": "../../../../etc/passwd"}, cid)],
            [tool_call("grep", '{"pattern": "unterminated', cid)],
            [tool_call("run_shell", {"cmd": "rm -rf /"}, cid)],
            [tool_call("grep", {"pattern": word}, cid + "a"), tool_call("find_files", {"pattern": "**/*.go"}, cid + "b")],
            [tool_call("grep", {"pattern": "(unclosed"}, cid)],
            [tool_call("submit", {"regions": [{"path": "does/not/exist.py", "start_line": 1, "end_line": 9}]}, cid)],
        ]
        if step < len(steps):
            return msg(calls=steps[step])
        good = regions_from(messages) + [{"path": "nope.txt", "start_line": 1, "end_line": 2}]
        good[0]["end_line"] = 10_000_000  # must be clipped to the file
        return msg(calls=[tool_call("submit", {"regions": good}, cid)])
    # official
    if step == 0:
        return msg("Let me think about where to look first.")
    if step == 1:
        return msg(calls=[tool_call("grep", {"pattern": word, "glob": "*.{c,h,py,rb,rs,go}"}, cid)])
    listing = "\n".join(f"- {p}:{5 + i}-{80 + i}" for i, p in enumerate(paths[:6])) or "- README.md:1-20"
    return msg("Done exploring.\n\nRELEVANT_FILES:\n" + listing + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # quiet
        if ARGS.verbose:
            super().log_message(fmt, *a)

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client timed out and went away

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": {"message": "not found"}})
        prompt_chars = len(json.dumps(body.get("messages", []))) + len(json.dumps(body.get("tools", [])))
        prompt_tokens = prompt_chars // 4
        if prompt_tokens > ARGS.n_ctx:
            return self._send(400, {"error": {"message": f"the request exceeds the available context size "
                                                          f"({prompt_tokens} > {ARGS.n_ctx})", "type": "exceed_context_size_error"}})
        code, message = reply(body)
        if code != 200:
            return self._send(code, message)
        completion_tokens = max(1, len(json.dumps(message)) // 4)
        self._send(200, {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
            "timings": {"prompt_n": prompt_tokens, "prompt_ms": prompt_tokens * 2.0, "predicted_n": completion_tokens,
                        "predicted_ms": completion_tokens * 50.0, "predicted_per_second": 20.0},
        })


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--n-ctx", type=int, default=32768, help="reject prompts above this many (mock) tokens")
    ap.add_argument("--slow-s", type=float, default=4.0, help="how long the flaky script's slow response takes")
    ap.add_argument("--verbose", action="store_true")
    ARGS = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"mock OpenAI server on http://127.0.0.1:{ARGS.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""OpenAI-compatible pass-through in front of bmoe-server that normalises tool calls.

Some GGUF conversions carry a chat template whose tool-call syntax the server's parser returns as
plain `content` (e.g. Qwen's <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>).
This proxy forwards every request unchanged and, when the answer carries no `tool_calls` but its text
holds such a block, lifts it into standard `tool_calls` (and <think>…</think> into `reasoning_content`),
so every model looks the same to the benchmark harnesses.

usage: toolproxy.py [--listen 8766] [--upstream http://127.0.0.1:8765]
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THINK = re.compile(r"<think>(.*?)</think>", re.S)
CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)
FUNC = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|\Z)", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.S)


def coerce(value, schema):
    """A parameter arrives as text; give it the JSON type the tool's schema declares."""
    v = value.strip("\n")
    t = (schema or {}).get("type")
    if t == "string":
        return v
    try:
        return json.loads(v)
    except Exception:
        return v


INK_THINK = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|\Z)", re.S)
INK_CALL = re.compile(r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|\Z)", re.S)
INK_MSG = re.compile(r"<\|message_model\|>(.*?)(?:<\|end_message\|>|\Z)", re.S)
INK_TOKEN = re.compile(r"<\|[a-z_]+\|>")


def lift_inkling(message):
    """Inkling's own turn syntax: <|message_model|>[<|content_thinking|>…|NAME<|content_invoke_tool_json|>{…}|text]<|end_message|>."""
    text = message["content"]
    out = dict(message)
    reasoning, calls, plain = [], [], []
    for seg in INK_MSG.findall(text) or [text]:
        if "<|content_thinking|>" in seg:
            reasoning.append(seg.split("<|content_thinking|>", 1)[1].strip())
        elif "<|content_invoke_tool_json|>" in seg:
            head, raw = seg.split("<|content_invoke_tool_json|>", 1)
            try:
                obj = json.loads(raw.strip())
            except Exception:
                try:
                    obj, _ = json.JSONDecoder().raw_decode(raw.strip())
                except Exception:
                    plain.append(seg)
                    continue
            name = obj.get("name") or head.strip()
            args = obj.get("args", obj.get("arguments", {}))
            calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        else:
            plain.append(INK_TOKEN.sub("", seg).strip())
    if reasoning and not out.get("reasoning_content"):
        out["reasoning_content"] = "\n".join(reasoning)
    if calls:
        out["tool_calls"] = calls
    body = "\n".join(p for p in plain if p)
    out["content"] = body or (None if calls else "")
    return out


def lift(message, tools):
    if message.get("tool_calls"):
        return message
    text = message.get("content") or ""
    if not isinstance(text, str):
        return message
    if "<|message_model|>" in text or "<|content_invoke_tool_json|>" in text or "<|content_thinking|>" in text:
        return lift_inkling(message)
    reasoning = [m.strip() for m in THINK.findall(text)]
    # an unterminated <think> (answer cut at max_tokens) is all reasoning
    body = THINK.sub("", text)
    if "<think>" in body:
        head, _, tail = body.partition("<think>")
        reasoning.append(tail.strip())
        body = head
    elif "</think>" in body:  # template opened the think block in the prompt
        head, _, tail = body.partition("</think>")
        reasoning.append(head.strip())
        body = tail
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {})
               for t in tools or [] if t.get("type") == "function"}
    calls = []
    for block in CALL.findall(body):
        block = block.strip()
        fm = FUNC.search(block)
        if fm:
            name = fm.group(1)
            args = {k: coerce(v, schemas.get(name, {}).get(k)) for k, v in PARAM.findall(fm.group(2))}
        else:
            try:
                obj = json.loads(block)
                name = obj.get("name")
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    args = json.loads(args)
            except Exception:
                continue
        if name:
            calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    out = dict(message)
    if reasoning and not out.get("reasoning_content"):
        out["reasoning_content"] = "\n".join(r for r in reasoning if r)
    if calls:
        out["tool_calls"] = calls
        body = CALL.sub("", body)
    if reasoning or calls:
        out["content"] = body.strip() or (None if calls else "")
    return out


class Handler(BaseHTTPRequestHandler):
    upstream = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _forward(self, body=None):
        req = urllib.request.Request(self.upstream + self.path, body, method=self.command,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=7200) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception as e:  # upstream down: an error the client can retry on
            return 502, json.dumps({"error": str(e)}).encode()

    def _send(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(*self._forward())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        tools = None
        if self.path.endswith("/chat/completions"):
            try:
                req = json.loads(raw)
                req.pop("stream", None)  # harnesses read whole answers
                tools = req.get("tools")
                raw = json.dumps(req).encode()
            except Exception:
                pass
        status, data = self._forward(raw)
        if status == 200 and self.path.endswith("/chat/completions"):
            try:
                resp = json.loads(data)
                for ch in resp.get("choices", []):
                    ch["message"] = lift(ch.get("message", {}), tools)
                    if ch["message"].get("tool_calls") and ch.get("finish_reason") == "stop":
                        ch["finish_reason"] = "tool_calls"
                data = json.dumps(resp).encode()
            except Exception as e:
                print("toolproxy: left answer as is:", e, file=sys.stderr)
        self._send(status, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=8766)
    ap.add_argument("--upstream", default="http://127.0.0.1:8765")
    a = ap.parse_args()
    Handler.upstream = a.upstream.rstrip("/")
    ThreadingHTTPServer(("127.0.0.1", a.listen), Handler).serve_forever()

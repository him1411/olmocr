"""Stand-in for an Anthropic-compatible Messages endpoint, for tests without an API key.

It never contacts a real model. It listens for HTTP requests, writes one JSON line
per request to standard output (method, path, header names, and a summary of the
request body without message contents or credential values) and answers according to
STUB_MODE:

  auth_error  (default)  401 with an ``authentication_error`` body, as a real endpoint
                         answers a bad key
  scripted               plays a fixed two-turn script: the first reply asks the agent
                         to run its file-writing tool with STUB_OUTPUT_TEXT as content
                         of STUB_OUTPUT_PATH, the reply after the tool result ends the
                         turn. Token usage in the replies is fixed and made up.
  hang                   accepts the request and never answers

Usage:  python3 stub_model_api.py [--port 8080]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = os.environ.get("STUB_MODE", "auth_error")
OUTPUT_PATH = os.environ.get("STUB_OUTPUT_PATH", "/workspace/output.md")
OUTPUT_TEXT = os.environ.get("STUB_OUTPUT_TEXT", "Scripted output written by the stub model.\n")
WRITE_TOOL = os.environ.get("STUB_WRITE_TOOL", "Write")
USAGE = {"input_tokens": 1200, "output_tokens": 80, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
_log_lock = threading.Lock()


def log(record: dict) -> None:
    with _log_lock:
        sys.stdout.write(json.dumps(record, sort_keys=True) + "\n")
        sys.stdout.flush()


def summarize_body(raw: bytes) -> dict:
    try:
        body = json.loads(raw)
    except ValueError:
        return {"body_bytes": len(raw)}
    if not isinstance(body, dict):
        return {"body_bytes": len(raw)}
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    last = messages[-1] if messages else {}
    content = last.get("content") if isinstance(last, dict) else None
    last_types = [part.get("type") for part in content if isinstance(part, dict)] if isinstance(content, list) else ["text"]
    return {
        "body_bytes": len(raw),
        "model": body.get("model"),
        "stream": bool(body.get("stream")),
        "max_tokens": body.get("max_tokens"),
        "n_messages": len(messages),
        "last_role": last.get("role") if isinstance(last, dict) else None,
        "last_content_types": last_types,
        "tool_names": sorted(tool.get("name", "?") for tool in tools if isinstance(tool, dict)),
        "has_system": bool(body.get("system")),
    }


def scripted_reply(body: dict) -> tuple[list[dict], str]:
    """Return (content blocks, stop reason) for the next scripted turn."""
    messages = body.get("messages") or []
    tool_names = {tool.get("name") for tool in body.get("tools") or [] if isinstance(tool, dict)}
    last = messages[-1] if messages else {}
    content = last.get("content") if isinstance(last, dict) else None
    after_tool = isinstance(content, list) and any(isinstance(part, dict) and part.get("type") == "tool_result" for part in content)
    if WRITE_TOOL in tool_names and not after_tool:
        block = {
            "type": "tool_use",
            "id": "toolu_stub_" + uuid.uuid4().hex[:16],
            "name": WRITE_TOOL,
            "input": {"file_path": OUTPUT_PATH, "content": OUTPUT_TEXT},
        }
        return [block], "tool_use"
    return [{"type": "text", "text": "Done."}], "end_turn"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "stub-model-api"

    def log_message(self, *_args) -> None:  # silence the default access log
        return

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.send_header("request-id", "req_stub_" + uuid.uuid4().hex[:12])
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, events: list[tuple[str, dict]]) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.send_header("request-id", "req_stub_" + uuid.uuid4().hex[:12])
        self.end_headers()
        for name, payload in events:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()
        self.close_connection = True

    def _handle(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b""
        record = {
            "time": round(time.time(), 3),
            "method": self.command,
            "path": self.path,
            "header_names": sorted(name.lower() for name in self.headers.keys()),
            "mode": MODE,
            **summarize_body(raw),
        }
        log(record)

        if MODE == "hang":
            time.sleep(10**6)
            return
        is_messages = self.command == "POST" and self.path.split("?")[0].rstrip("/").endswith("/v1/messages")
        if MODE == "auth_error" or not is_messages:
            if MODE == "scripted" and not is_messages:
                self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": "not found"}})
                return
            self._send_json(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
            return

        body = json.loads(raw)
        blocks, stop_reason = scripted_reply(body)
        message = {
            "id": "msg_stub_" + uuid.uuid4().hex[:16],
            "type": "message",
            "role": "assistant",
            "model": body.get("model") or "stub",
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": USAGE,
        }
        if not body.get("stream"):
            self._send_json(200, message)
            return

        events: list[tuple[str, dict]] = [
            ("message_start", {"type": "message_start", "message": {**message, "content": [], "stop_reason": None, "usage": {**USAGE, "output_tokens": 1}}})
        ]
        for index, block in enumerate(blocks):
            if block["type"] == "text":
                events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}))
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": block["text"]}}))
            else:
                start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": start}))
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
        events.append(
            (
                "message_delta",
                {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": USAGE["output_tokens"]}},
            )
        )
        events.append(("message_stop", {"type": "message_stop"}))
        self._send_sse(events)

    do_GET = do_POST = do_HEAD = do_PUT = _handle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    log({"time": round(time.time(), 3), "event": "listening", "port": args.port, "mode": MODE})
    server.serve_forever()


if __name__ == "__main__":
    main()

"""A local HTTP server that answers like an OpenAI-compatible chat API, or misbehaves on request."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "sk-test-0123456789abcdef"


def script_lines(body: dict) -> list[tuple[int, str]]:
    """The numbered lines of a crude-line request."""
    rows = [r.split("\t", 1) for r in body["messages"][-1]["content"].split("\n")]
    return [(int(r[0]), r[1]) for r in rows if len(r) == 2]


def flag_naughty(body: dict) -> str:
    """Judge: every line with the word NAUGHTY is crude."""
    return json.dumps({"lines": [{"n": n, "words": "NAUGHTY", "category": "sexual", "confidence": 90, "reason": "a joke"}
                                 for n, t in script_lines(body) if "NAUGHTY" in t]})


class FakeLLM:
    """`script`: what successive chat requests get (the last one repeats); each entry is an answer
    text, a function of the request body returning one, a dict {"status", "body", "headers"} or
    {"finish", "content"}, or {"sleep": seconds}."""

    def __init__(self, *script, balance=None):
        self.script, self.balance = list(script) or [flag_naughty], balance
        self.requests: list[dict] = []
        self.auth: list[str | None] = []
        self._lock = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, status, data, headers=None):
                raw = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                ok = self.path == "/user/balance" and fake.balance is not None
                self._send(200 if ok else 404, fake.balance if ok else {"error": {"message": "Not Found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake._lock:
                    fake.requests.append(dict(body, _path=self.path))
                    fake.auth.append(self.headers.get("Authorization"))
                    step = fake.script.pop(0) if len(fake.script) > 1 else fake.script[0]
                if callable(step):
                    step = step(body)
                if isinstance(step, str):
                    step = {"content": step}
                if "sleep" in step:
                    time.sleep(step["sleep"])
                try:
                    if "status" in step:
                        return self._send(step["status"], step.get("body", {"error": {"message": "nope"}}), step.get("headers"))
                    doc = {"id": "x", "object": "chat.completion", "model": body["model"],
                           "choices": [{"index": 0, "finish_reason": step.get("finish", "stop"),
                                        "message": {"role": "assistant", "content": step.get("content", "")}}],
                           "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                                     "prompt_cache_hit_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 4}}}
                    self._send(200, b"\n\n\n" + json.dumps(doc).encode())   # DeepSeek keeps waiting requests alive with blank lines
                except OSError:
                    pass    # the client gave up

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def conn(self, **kw) -> dict:
        return {"url": self.url, "model": "m1", "key": KEY, **kw}

    def close(self):
        self.server.shutdown()
        self.server.server_close()

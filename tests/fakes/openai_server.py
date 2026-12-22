"""An in-process OpenAI-compatible server for tests. No model, no network."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Reply = str | dict[str, Any] | Callable[[dict[str, Any]], "str | dict[str, Any]"]


def _tool_delta(call: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"delta": {"tool_calls": [call]}}]}


class FakeOpenAI:
    """Configure ``reply``/``failures``, then read ``requests`` afterwards.

    ``reply`` is the assistant text, a message dict (``content``, ``reasoning``,
    ``tool_calls``, plus optional ``finish_reason``), or a function of the
    request body. ``failures`` is a queue of ``(status, body)`` served first on
    any POST. ``lora_status`` lets adapter loads fail.
    """

    def __init__(self, reply: Reply = "ok", *, models: list[str] | None = None) -> None:
        self.reply = reply
        self.models = models if models is not None else ["base-model"]
        self.cards: dict[str, dict[str, Any]] = {}  # extra /v1/models fields by name
        self.failures: list[tuple[int, Any]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.headers: list[dict[str, str]] = []
        self.healthy = True
        self.lora_status = 200
        self.truncate_stream = False
        self.metrics = 'vllm:kv_cache_usage_perc{engine="0"} 0.25\n'
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def base_url(self) -> str:
        return f"{self.root}/v1"

    def __enter__(self) -> FakeOpenAI:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()

    def bodies(self, path: str = "/v1/chat/completions") -> list[dict[str, Any]]:
        return [body for route, body in self.requests if route == path]

    def _message(self, body: dict[str, Any]) -> dict[str, Any]:
        value = self.reply(body) if callable(self.reply) else self.reply
        return {"content": value} if isinstance(value, str) else dict(value)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None: ...

            def _send(self, status: int, payload: Any, kind: str = "application/json") -> None:
                raw = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send(200 if fake.healthy else 503, "")
                elif self.path == "/metrics":
                    self._send(200, fake.metrics, "text/plain")
                elif self.path == "/v1/models":
                    self._send(
                        200, {"data": [{"id": m, **fake.cards.get(m, {})} for m in fake.models]}
                    )
                else:
                    self._send(404, {"error": {"message": f"no route {self.path}"}})

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                with fake._lock:
                    fake.requests.append((self.path, body))
                    fake.headers.append(dict(self.headers.items()))
                    failure = fake.failures.pop(0) if fake.failures else None
                if failure is not None:
                    self._send(*failure)
                elif self.path == "/v1/chat/completions":
                    if body.get("model") not in fake.models:
                        self._send(404, {"error": {"message": f"no model {body.get('model')}"}})
                    elif body.get("stream"):
                        self._stream(fake._message(body))
                    else:
                        self._complete(fake._message(body))
                elif self.path == "/v1/load_lora_adapter":
                    if fake.lora_status == 200 and body["lora_name"] not in fake.models:
                        fake.models.append(body["lora_name"])
                    self._send(fake.lora_status, {"error": {"message": "adapter load failed"}})
                elif self.path == "/v1/unload_lora_adapter":
                    if body["lora_name"] in fake.models:
                        fake.models.remove(body["lora_name"])
                    self._send(200, "")
                else:
                    self._send(404, {"error": {"message": f"no route {self.path}"}})

            def _complete(self, message: dict[str, Any]) -> None:
                finish = message.pop("finish_reason", "stop")
                words = len(str(message.get("content") or "").split())
                self._send(
                    200,
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", **message},
                                "finish_reason": finish,
                            }
                        ],
                        "usage": {"prompt_tokens": 7, "completion_tokens": words},
                    },
                )

            def _stream(self, message: dict[str, Any]) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def event(value: Any) -> None:
                    data = value if isinstance(value, str) else json.dumps(value)
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()

                finish = message.pop("finish_reason", "stop")
                if message.get("reasoning"):
                    event({"choices": [{"delta": {"reasoning": message["reasoning"]}}]})
                text = str(message.get("content") or "")
                # Three-character deltas split tags such as </think> across events.
                for i in range(0, len(text), 3):
                    event({"choices": [{"delta": {"content": text[i : i + 3]}}]})
                for index, call in enumerate(message.get("tool_calls") or ()):
                    function = call["function"]
                    head = {"index": index, "id": call.get("id", f"call_{index}")}
                    event(_tool_delta({**head, "function": {"name": function["name"]}}))
                    arguments = function["arguments"]
                    for i in range(0, len(arguments), 5):
                        part = {"index": index, "function": {"arguments": arguments[i : i + 5]}}
                        event(_tool_delta(part))
                if fake.truncate_stream:
                    return
                event({"choices": [{"delta": {}, "finish_reason": finish}]})
                event(
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 7, "completion_tokens": len(text.split())},
                    }
                )
                event("[DONE]")

        return Handler

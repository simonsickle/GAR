"""Small, loopback-only OpenAI chat client for llama.cpp."""

from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass
from urllib.parse import urlsplit


class ModelError(RuntimeError):
    """A request failed, or the local model did not finish a structured response."""


@dataclass(frozen=True)
class Call:
    stage: str
    seconds: float
    input_tokens: int
    output_tokens: int


class LocalModel:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8080/v1",
        model: str | None = None,
        seed: int = 42,
        timeout: int = 180,
    ):
        target = urlsplit(url)
        if (
            target.scheme != "http"
            or target.hostname not in {"127.0.0.1", "::1", "localhost"}
            or target.username
            or target.password
            or target.query
            or target.fragment
        ):
            raise ValueError("Use a loopback HTTP endpoint, e.g. http://127.0.0.1:8080/v1")
        self.host = target.hostname
        self.port = target.port or 80
        self.prefix = target.path.rstrip("/")
        self.timeout = timeout
        self.seed = seed
        self.model = model or self._first_model()

    def _request(self, path: str, payload=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request(
                "POST" if body else "GET",
                self.prefix + path,
                body,
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status != 200:
                raise ModelError(f"Local server HTTP {response.status}: {raw[:320]!r}")
            return json.loads(raw)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise ModelError(f"Check the local model at {self.host}:{self.port}: {exc}") from exc
        finally:
            conn.close()

    def _first_model(self) -> str:
        models = self._request("/models").get("data", [])
        if len(models) != 1:
            raise ModelError("Expected one loaded model. Set --model explicitly.")
        return models[0]["id"]

    def generate(
        self, stage: str, system: str, user: str, schema: dict, limit: int
    ) -> tuple[dict, Call]:
        started = time.perf_counter()
        reply = self._request(
            "/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": stage, "strict": True, "schema": schema},
                },
                "temperature": 0,
                "seed": self.seed,
                "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False},
                "cache_prompt": False,
            },
        )
        elapsed = time.perf_counter() - started
        try:
            choice = reply["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ModelError(f"{stage} did not finish: {choice['finish_reason']}")
            value = json.loads(choice["message"]["content"])
            if not isinstance(value, dict):
                raise ModelError(f"Expected a JSON object from {stage}")
            usage = reply["usage"]
            return value, Call(stage, elapsed, usage["prompt_tokens"], usage["completion_tokens"])
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ModelError(f"Invalid structured response in {stage}: {exc}") from exc

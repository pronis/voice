"""The core, as far as this sidecar is concerned: one chat-completions URL.

OpenJarvis' gateway speaks the OpenAI shape, so this is stdlib urllib and no
client library. `urlopen` is injectable so the tests never open a socket.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class GatewayError(RuntimeError):
    pass


class GatewayChatClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "local",
        system_prompt: str | None = None,
        timeout: float = 60.0,
        urlopen: Callable = urllib.request.urlopen,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.system_prompt = system_prompt
        self.timeout = timeout
        self._urlopen = urlopen

    def reply(self, text: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": text})
        payload = json.dumps(
            {"model": self.model, "messages": messages, "stream": False}
        ).encode()
        request = urllib.request.Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        with self._urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode())
        try:
            return body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise GatewayError(f"unexpected chat-completions response: {body!r}") from exc


class EchoChatClient:
    """A core stand-in for wiring tests and for a machine with no gateway running."""

    def __init__(self, template: str = "You said: {text}") -> None:
        self.template = template

    def reply(self, text: str) -> str:
        return self.template.format(text=text)

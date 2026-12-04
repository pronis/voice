import json
from contextlib import contextmanager

import pytest

from pronis_voice.gateway import EchoChatClient, GatewayChatClient, GatewayError


def fake_urlopen(body: dict, seen: list):
    @contextmanager
    def opener(request, timeout=None):
        seen.append((request.full_url, json.loads(request.data.decode()), timeout))

        class Response:
            def read(self):
                return json.dumps(body).encode()

        yield Response()

    return opener


def test_reply_posts_chat_completions_and_reads_the_choice():
    seen = []
    body = {"choices": [{"message": {"role": "assistant", "content": "hi there"}}]}
    client = GatewayChatClient(
        "http://127.0.0.1:18700/", model="m", system_prompt="be brief",
        urlopen=fake_urlopen(body, seen),
    )
    assert client.reply("hello") == "hi there"
    url, payload, timeout = seen[0]
    assert url == "http://127.0.0.1:18700/v1/chat/completions"
    assert payload["model"] == "m"
    assert payload["stream"] is False
    assert payload["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]
    assert timeout == 60.0


def test_unexpected_response_is_a_gateway_error():
    client = GatewayChatClient(urlopen=fake_urlopen({"error": "boom"}, []))
    with pytest.raises(GatewayError):
        client.reply("hello")


def test_echo_client_stands_in_for_a_core():
    assert EchoChatClient().reply("hello") == "You said: hello"

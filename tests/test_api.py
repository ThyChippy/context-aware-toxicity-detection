"""Tests for the moderation API (``toxmod.service.api``).

Uses a fake classifier so the endpoint logic (buffer integration, lobby
isolation, and train/serve formatting parity) is tested without loading the
model.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi.testclient import TestClient

from toxmod.data.windowing import ContextFormatter, Message
from toxmod.service.api import create_app
from toxmod.service.buffers import LobbyBuffer


@dataclass
class _Verdict:
    label: str
    label_id: int
    scores: dict[str, float]


class _FakeClassifier:
    """Records the windows it is asked to classify; returns a fixed verdict."""

    def __init__(self) -> None:
        self.windows: list[str] = []

    def predict(self, window: str) -> _Verdict:
        self.windows.append(window)
        return _Verdict("O", 0, {"O": 1.0, "E": 0.0, "I": 0.0, "A": 0.0})


def _formatter(n: int = 3) -> ContextFormatter:
    return ContextFormatter(
        n=n, separator=" [SEP] ", speaker_format="[{speaker}]: {text}"
    )


def _client(fake: _FakeClassifier, n: int = 3) -> TestClient:
    return TestClient(create_app(fake, _formatter(n), LobbyBuffer(maxlen=n)))


def test_moderate_returns_verdict() -> None:
    client = _client(_FakeClassifier())
    resp = client.post(
        "/moderate", json={"lobby_id": "A", "speaker": "alice", "message": "hi"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "O"
    assert set(body["scores"]) == {"O", "E", "I", "A"}
    assert "latency_ms" in body


def test_missing_speaker_is_rejected() -> None:
    """The speaker field is required (the formatter needs it)."""
    client = _client(_FakeClassifier())
    resp = client.post("/moderate", json={"lobby_id": "A", "message": "hi"})
    assert resp.status_code == 422


def test_lobbies_get_independent_context() -> None:
    """Lobby B's window must not contain lobby A's messages."""
    fake = _FakeClassifier()
    client = _client(fake)
    client.post(
        "/moderate", json={"lobby_id": "A", "speaker": "alice", "message": "hi"}
    )
    client.post("/moderate", json={"lobby_id": "A", "speaker": "bob", "message": "gg"})
    client.post(
        "/moderate", json={"lobby_id": "B", "speaker": "zoe", "message": "hello"}
    )
    # B's first message has no context: just the bare target.
    assert fake.windows[-1] == "hello"


def test_context_accumulates_within_a_lobby() -> None:
    """The previous message becomes context for the next call in the same lobby."""
    fake = _FakeClassifier()
    client = _client(fake)
    client.post(
        "/moderate", json={"lobby_id": "A", "speaker": "alice", "message": "hi"}
    )
    client.post(
        "/moderate",
        json={"lobby_id": "A", "speaker": "bob", "message": "you are trash"},
    )
    assert fake.windows[-1] == "[alice]: hi [SEP] you are trash"


def test_serving_window_is_byte_identical_to_training() -> None:
    """The live window equals the one training would produce for the same messages."""
    fmt = _formatter(n=3)
    convo = [("alice", "hi"), ("bob", "gg"), ("alice", "ez"), ("carol", "report")]

    # Training path: build via select_context over an ordered match.
    messages = [Message(1, i, s, t) for i, (s, t) in enumerate(convo)]
    offline = fmt.build(messages, target_index=3)

    # Serving path: feed the prior messages into a buffer, then format the target.
    buffers = LobbyBuffer(maxlen=3)
    for speaker, text in convo[:3]:
        buffers.append("L", Message(0, 0, speaker, text))
    online = fmt.format(Message(0, 0, "carol", "report"), buffers.context("L"))

    assert online == offline


def test_websocket_streams_verdicts_with_context() -> None:
    """The WS transport classifies in lobby context, just like POST /moderate."""
    fake = _FakeClassifier()
    client = _client(fake)
    with client.websocket_connect("/ws/A") as ws:
        ws.send_json({"speaker": "alice", "message": "hi"})
        first = ws.receive_json()
        ws.send_json({"speaker": "bob", "message": "you are trash"})
        second = ws.receive_json()

    assert first["label"] == "O"
    assert set(second["scores"]) == {"O", "E", "I", "A"}
    # The second message saw the first as context (shared buffer + formatter).
    assert fake.windows[-1] == "[alice]: hi [SEP] you are trash"


def test_websocket_rejects_missing_fields() -> None:
    """A malformed WS payload yields an error message, not a crash."""
    client = _client(_FakeClassifier())
    with client.websocket_connect("/ws/A") as ws:
        ws.send_json({"speaker": "alice"})  # no message
        resp = ws.receive_json()
    assert "error" in resp

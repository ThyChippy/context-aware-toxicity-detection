"""Tests for per-lobby context buffers (``toxmod.service.buffers``)."""

from __future__ import annotations

from toxmod.data.windowing import Message
from toxmod.service.buffers import LobbyBuffer


def _msg(speaker: str, text: str) -> Message:
    return Message(match_id=0, seq=0, speaker=speaker, text=text)


def test_lobbies_are_independent() -> None:
    """A message in one lobby never appears in another's context."""
    buffers = LobbyBuffer(maxlen=5)
    buffers.append("A", _msg("alice", "a1"))
    buffers.append("B", _msg("bob", "b1"))

    assert [m.text for m in buffers.context("A")] == ["a1"]
    assert [m.text for m in buffers.context("B")] == ["b1"]


def test_buffer_keeps_only_last_n() -> None:
    """The deque is bounded to N, dropping the oldest."""
    buffers = LobbyBuffer(maxlen=2)
    for text in ("1", "2", "3"):
        buffers.append("A", _msg("x", text))
    assert [m.text for m in buffers.context("A")] == ["2", "3"]


def test_zero_maxlen_keeps_no_context() -> None:
    """maxlen=0 (the N=0 baseline) holds no context."""
    buffers = LobbyBuffer(maxlen=0)
    buffers.append("A", _msg("x", "1"))
    assert buffers.context("A") == []


def test_unknown_lobby_has_empty_context() -> None:
    """A lobby's first message has no prior context."""
    buffers = LobbyBuffer(maxlen=3)
    assert buffers.context("never-seen") == []


def test_context_is_a_snapshot() -> None:
    """The returned list does not change when the buffer is later appended to."""
    buffers = LobbyBuffer(maxlen=3)
    buffers.append("A", _msg("x", "1"))
    snapshot = buffers.context("A")
    buffers.append("A", _msg("x", "2"))
    assert [m.text for m in snapshot] == ["1"]

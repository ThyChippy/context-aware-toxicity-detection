"""Per-lobby rolling context state.

``LobbyBuffer`` holds an independent ``deque(maxlen=N)`` per ``lobby_id`` so
concurrent lobby conversations never share context. A lock guards the buffer
map because FastAPI runs sync handlers in a thread pool.
"""

from __future__ import annotations

import threading
from collections import deque

from toxmod.data.windowing import Message


class LobbyBuffer:
    """Independent bounded context buffers, one per lobby."""

    def __init__(self, maxlen: int) -> None:
        """Initialise the buffer manager.

        Args:
            maxlen: Context window size ``N``. Each lobby keeps its most recent
                ``maxlen`` messages; ``maxlen=0`` keeps none.
        """
        self._maxlen = maxlen
        self._buffers: dict[str, deque[Message]] = {}
        self._lock = threading.Lock()

    def context(self, lobby_id: str) -> list[Message]:
        """Return a snapshot of the lobby's context messages, oldest first."""
        with self._lock:
            buffer = self._buffers.get(lobby_id)
            return list(buffer) if buffer is not None else []

    def append(self, lobby_id: str, message: Message) -> None:
        """Append a message to its lobby's buffer (context for the next call)."""
        with self._lock:
            buffer = self._buffers.get(lobby_id)
            if buffer is None:
                buffer = deque(maxlen=self._maxlen)
                self._buffers[lobby_id] = buffer
            buffer.append(message)

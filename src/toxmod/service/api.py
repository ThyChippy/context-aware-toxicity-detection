"""FastAPI moderation service.

Each incoming message is formatted with the same :class:`ContextFormatter`
used in training, classified, and then appended to its lobby's buffer as
context for the next call — appended after the window is built, so a message
is never in its own context. Both transports (``POST /moderate`` and
``WS /ws/{lobby_id}``) share that one ``classify`` step.

:func:`create_app` takes injected dependencies so tests can use a fake
classifier; :func:`get_app` wires the real artifact from config::

    uvicorn toxmod.service.api:get_app --factory
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from toxmod.config import load_config
from toxmod.data.windowing import ContextFormatter, Message
from toxmod.service.buffers import LobbyBuffer
from toxmod.service.schemas import ModerateRequest, ModerateResponse

if TYPE_CHECKING:
    from toxmod.model.predict import Verdict

# match_id/seq are unused at serve time (the buffer keeps arrival order and the
# formatter reads only speaker/text), so a fixed placeholder is fine.
_SERVE_MATCH_ID = 0
_SERVE_SEQ = 0


class SupportsPredict(Protocol):
    """The minimal classifier interface the API depends on."""

    def predict(self, window: str) -> Verdict: ...


def create_app(
    classifier: SupportsPredict, formatter: ContextFormatter, buffers: LobbyBuffer
) -> FastAPI:
    """Build the moderation app around injected dependencies.

    Args:
        classifier: Anything with ``predict(window) -> Verdict`` (real or fake).
        formatter: The shared context formatter (same config as training).
        buffers: Per-lobby rolling context state.

    Returns:
        A configured :class:`FastAPI` app exposing ``POST /moderate`` and
        ``WS /ws/{lobby_id}``.
    """
    app = FastAPI(title="toxmod moderation API")

    def classify(lobby_id: str, speaker: str, message: str) -> ModerateResponse:
        """Classify one message in its lobby context; roll the buffer forward."""
        target = Message(_SERVE_MATCH_ID, _SERVE_SEQ, speaker, message)
        window = formatter.format(target, buffers.context(lobby_id))

        start = time.perf_counter()
        verdict = classifier.predict(window)
        latency_ms = (time.perf_counter() - start) * 1000.0

        buffers.append(lobby_id, target)  # becomes context for the next call
        return ModerateResponse(
            label=verdict.label,
            label_id=verdict.label_id,
            scores=verdict.scores,
            latency_ms=latency_ms,
        )

    @app.post("/moderate", response_model=ModerateResponse)
    def moderate(request: ModerateRequest) -> ModerateResponse:
        return classify(request.lobby_id, request.speaker, request.message)

    @app.websocket("/ws/{lobby_id}")
    async def moderate_stream(websocket: WebSocket, lobby_id: str) -> None:
        """Stream verdicts: receive ``{speaker, message}`` JSON, send a verdict."""
        await websocket.accept()
        try:
            while True:
                payload = await websocket.receive_json()
                speaker = str(payload.get("speaker", "")).strip()
                message = str(payload.get("message", "")).strip()
                if not speaker or not message:
                    await websocket.send_json(
                        {"error": "speaker and message are required"}
                    )
                    continue
                # Run the (blocking) classification off the event loop.
                response = await run_in_threadpool(classify, lobby_id, speaker, message)
                await websocket.send_json(response.model_dump())
        except WebSocketDisconnect:
            return

    return app


def get_app() -> FastAPI:
    """Build the production app from config, loading the trained artifact.

    Run with ``uvicorn toxmod.service.api:get_app --factory``.
    """
    from toxmod.model.artifact import assert_artifact_matches_config
    from toxmod.model.predict import ToxicityClassifier  # lazy: keeps torch off import

    config = load_config()
    artifact_dir = config.paths.artifacts_for_n(config.window.n)
    # Fail fast if the artifact was trained with different formatting settings.
    assert_artifact_matches_config(config, artifact_dir)
    classifier = ToxicityClassifier(artifact_dir, max_length=config.model.max_length)
    formatter = ContextFormatter(
        n=config.window.n,
        separator=config.window.separator,
        speaker_format=config.window.speaker_format,
        normalize_speaker=config.window.normalize_speaker,
    )
    buffers = LobbyBuffer(maxlen=config.window.n)
    return create_app(classifier, formatter, buffers)

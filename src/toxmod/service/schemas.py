"""Pydantic request/response models for the moderation API.

The request carries ``speaker`` because the context formatter renders context
messages as ``[speaker]: text`` and, under speaker normalisation, needs the
sender's identity to decide ``SELF``/``OTHER``. With
``speaker_format="{text}"`` the field is simply unused.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModerateRequest(BaseModel):
    """An incoming chat message to moderate (all fields required)."""

    lobby_id: str = Field(min_length=1, description="Lobby the message belongs to.")
    speaker: str = Field(min_length=1, description="Display name of the sender.")
    message: str = Field(min_length=1, description="The message text to classify.")


class ModerateResponse(BaseModel):
    """A moderation verdict for one message."""

    label: str = Field(description="Predicted class (O/E/I/A).")
    label_id: int = Field(description="Integer id of the predicted class.")
    scores: dict[str, float] = Field(description="Per-class probabilities.")
    latency_ms: float = Field(description="Server-side classification time.")

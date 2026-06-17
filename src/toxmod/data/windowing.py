"""Context window selection and formatting.

Concatenates a target utterance with its preceding ``N`` same-match messages
into one model-input string. Training (``prepare_data``) and serving
(:mod:`toxmod.service`) both use this :class:`ContextFormatter`, so the model
is always served the exact string format it was trained on — do not
re-implement the formatting elsewhere.

:func:`select_context` enforces two invariants: the window never contains a
message with ``seq`` >= the target's, and never crosses a match boundary.

Context messages are rendered via ``speaker_format`` and joined by the
separator; the target is appended as bare text (no speaker prefix) so its
rendering is identical at train and serve time. With ``N = 0`` the window is
just the target text. When ``normalize_speaker`` is set, context speakers
become ``SELF``/``OTHER`` relative to the target's author — this needs the
sender id at serve time.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class Message(NamedTuple):
    """A single chat utterance, in canonical form."""

    match_id: int
    seq: int
    speaker: str
    text: str


def select_context(
    messages: Sequence[Message], target_index: int, n: int
) -> list[Message]:
    """Return the up-to-``n`` messages that form the target's context.

    The returned messages are, in ascending ``seq`` order, the ``n`` nearest
    messages in the same match and strictly prior to the target in ``seq``.

    Args:
        messages: Candidate messages (typically all utterances of one match).
        target_index: Index of the target message within ``messages``.
        n: Maximum number of context messages (``n = 0`` => no context).

    Returns:
        The selected context messages in ascending ``seq`` order (possibly empty).
    """
    if n <= 0:
        return []

    target = messages[target_index]
    prior = [
        m
        for i, m in enumerate(messages)
        if i != target_index
        and m.match_id == target.match_id  # never cross a match boundary
        and m.seq < target.seq  # never include a present/future message
    ]
    prior.sort(key=lambda m: m.seq)
    return prior[-n:]


# Role tokens used in place of the raw handle when ``normalize_speaker`` is on.
SELF_ROLE = "SELF"
OTHER_ROLE = "OTHER"


class ContextFormatter:
    """Formats a target message plus its context into one model-input string."""

    def __init__(
        self,
        n: int,
        separator: str,
        speaker_format: str,
        normalize_speaker: bool = False,
    ) -> None:
        """Initialise the formatter.

        Args:
            n: Context window size (``0`` => context-blind baseline).
            separator: String placed between messages (e.g. ``" [SEP] "``).
            speaker_format: Template for a context message, with ``{speaker}`` and
                ``{text}`` fields (e.g. ``"[{speaker}]: {text}"``). Use ``"{text}"``
                to drop the speaker entirely.
            normalize_speaker: If true, render ``{speaker}`` as ``SELF``/``OTHER``
                relative to the target's author instead of the raw handle.
        """
        self.n = n
        self.separator = separator
        self.speaker_format = speaker_format
        self.normalize_speaker = normalize_speaker

    def _render_context(self, message: Message, target_speaker: str) -> str:
        """Render one context message, applying speaker normalisation if enabled."""
        if self.normalize_speaker:
            speaker = SELF_ROLE if message.speaker == target_speaker else OTHER_ROLE
        else:
            speaker = message.speaker
        return self.speaker_format.format(speaker=speaker, text=message.text)

    def format(self, target: Message, context: Sequence[Message]) -> str:
        """Build the input string for a target and its context.

        Args:
            target: The target message; its ``text`` is rendered bare, and its
                ``speaker`` is used only for ``SELF``/``OTHER`` normalisation.
            context: Context messages in chronological order (as returned by
                :func:`select_context`); empty for the baseline.

        Returns:
            ``"[s1]: t1 [SEP] [s2]: t2 [SEP] target"``, or just the target text
            when there is no context.
        """
        rendered = [self._render_context(m, target.speaker) for m in context]
        rendered.append(target.text)
        return self.separator.join(rendered)

    def build(self, messages: Sequence[Message], target_index: int) -> str:
        """Select context for ``messages[target_index]`` and format the window."""
        context = select_context(messages, target_index, self.n)
        return self.format(messages[target_index], context)

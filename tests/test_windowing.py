"""Tests for the shared context formatter (``toxmod.data.windowing``).

Covers the two leakage guarantees — the window never contains a message with
``seq`` >= the target's and never crosses a match boundary — plus the
formatting contract (separators, speaker prefixes, the N=0 baseline) that
must stay identical between training and serving.
"""

from __future__ import annotations

from toxmod.data.windowing import ContextFormatter, Message, select_context

# A small fixture: two interleaved matches, with a tie in seq within match 1.
MESSAGES = [
    Message(match_id=1, seq=10, speaker="alice", text="hello"),
    Message(match_id=2, seq=11, speaker="zoe", text="other match"),
    Message(match_id=1, seq=20, speaker="bob", text="hi"),
    Message(match_id=1, seq=20, speaker="cara", text="same second"),
    Message(match_id=1, seq=30, speaker="alice", text="target here"),
    Message(match_id=2, seq=31, speaker="zoe", text="other match later"),
    Message(match_id=1, seq=40, speaker="bob", text="future message"),
]
TARGET_INDEX = 4  # the match-1, seq=30 "target here" message


def test_window_excludes_future_messages() -> None:
    """No selected context message may have seq >= the target's seq."""
    target = MESSAGES[TARGET_INDEX]
    context = select_context(MESSAGES, TARGET_INDEX, n=10)
    assert context, "expected some context"
    assert all(m.seq < target.seq for m in context)


def test_window_excludes_same_seq_ties() -> None:
    """Messages with seq equal to the target's are excluded (strictly prior)."""
    # Build a target whose seq ties with another same-match message.
    msgs = [
        Message(match_id=1, seq=20, speaker="bob", text="tie a"),
        Message(match_id=1, seq=20, speaker="cara", text="tie b (target)"),
    ]
    context = select_context(msgs, target_index=1, n=10)
    assert context == []


def test_window_never_crosses_match_boundary() -> None:
    """Context must only contain messages from the target's own match."""
    target = MESSAGES[TARGET_INDEX]
    context = select_context(MESSAGES, TARGET_INDEX, n=10)
    assert all(m.match_id == target.match_id for m in context)
    # The other-match messages (indices 1, 5) must never appear.
    assert MESSAGES[1] not in context
    assert MESSAGES[5] not in context


def test_window_keeps_nearest_n_in_order() -> None:
    """When more than N prior messages exist, keep the N nearest, in seq order."""
    context = select_context(MESSAGES, TARGET_INDEX, n=2)
    # Prior same-match messages are seq 10, 20, 20; nearest two are the seq=20 pair.
    assert [m.seq for m in context] == [20, 20]
    assert [m.text for m in context] == ["hi", "same second"]


def test_empty_context_for_first_message() -> None:
    """The first message of a match has no prior context."""
    context = select_context(MESSAGES, target_index=0, n=5)
    assert context == []


def test_n_zero_yields_no_context() -> None:
    """N=0 (baseline) selects no context regardless of history."""
    assert select_context(MESSAGES, TARGET_INDEX, n=0) == []


def _formatter(n: int) -> ContextFormatter:
    return ContextFormatter(
        n=n, separator=" [SEP] ", speaker_format="[{speaker}]: {text}"
    )


def test_format_baseline_is_target_only() -> None:
    """With no context the window is exactly the target text (clean baseline)."""
    fmt = _formatter(n=0)
    assert fmt.build(MESSAGES, TARGET_INDEX) == "target here"


def test_format_context_string_is_byte_exact() -> None:
    """The full formatted string must match the agreed contract byte-for-byte."""
    fmt = _formatter(n=2)
    result = fmt.build(MESSAGES, TARGET_INDEX)
    assert result == "[bob]: hi [SEP] [cara]: same second [SEP] target here"


def test_format_target_has_no_speaker_prefix() -> None:
    """Target is rendered bare so train/serve formatting is identical."""
    fmt = _formatter(n=1)
    result = fmt.build(MESSAGES, TARGET_INDEX)
    # Ends with the bare target text, not "[alice]: target here".
    assert result.endswith(" [SEP] target here")
    assert "[alice]: target here" not in result


def test_normalize_speaker_marks_self_and_other() -> None:
    """With normalize_speaker on, context handles become SELF/OTHER vs the target."""
    msgs = [
        Message(match_id=1, seq=10, speaker="alice", text="mine"),
        Message(match_id=1, seq=20, speaker="bob", text="theirs"),
        Message(match_id=1, seq=30, speaker="alice", text="target"),
    ]
    fmt = ContextFormatter(
        n=5,
        separator=" [SEP] ",
        speaker_format="[{speaker}]: {text}",
        normalize_speaker=True,
    )
    # target's author is alice → her earlier line is SELF, bob's is OTHER.
    assert fmt.build(msgs, 2) == "[SELF]: mine [SEP] [OTHER]: theirs [SEP] target"


def test_strip_speaker_via_config() -> None:
    """speaker_format='{text}' drops the speaker with no code change."""
    fmt = ContextFormatter(n=5, separator=" [SEP] ", speaker_format="{text}")
    assert (
        fmt.build(MESSAGES, TARGET_INDEX)
        == "hello [SEP] hi [SEP] same second [SEP] target here"
    )

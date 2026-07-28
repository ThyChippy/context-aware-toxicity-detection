"""Streamlit mock-lobby demo for the moderation API.

Type messages into a mock game lobby and watch each one classified in the
context of the lobby's recent chat. All detection happens in the API; this UI
only sends messages and renders verdicts. Run the API first, then::

    streamlit run ui/app.py

The API base URL is read from ``$TOXMOD_API_URL`` (default ``http://localhost:8000``).
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("TOXMOD_API_URL", "http://localhost:8000")
LOBBY_ID = "demo-lobby"
SPEAKERS = ["alice", "bob", "carol", "dave"]
TOXIC_LABELS = {"E", "I"}
LABEL_NAMES = {"O": "ok", "E": "explicit toxic", "I": "implicit toxic", "A": "action"}

# A sequence whose final line is benign in isolation but toxic given the
# build-up — demonstrates that context changes the verdict.
SCRIPTED_DEMO = [
    ("alice", "nice ward placement"),
    ("bob", "we are losing so hard"),
    ("alice", "yeah carol keeps feeding"),
    ("bob", "carol should just uninstall the game"),
]


def _moderate(speaker: str, message: str) -> dict:
    """Send one message to the API; return the verdict (or an ``error`` dict)."""
    try:
        resp = requests.post(
            f"{API_URL}/moderate",
            json={"lobby_id": LOBBY_ID, "speaker": speaker, "message": message},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        return {"error": str(exc)}


def _send(speaker: str, message: str) -> None:
    """Classify a message and append it (with its verdict) to the transcript."""
    verdict = _moderate(speaker, message)
    st.session_state.transcript.append(
        {"speaker": speaker, "message": message, "verdict": verdict}
    )


st.set_page_config(page_title="toxmod — mock lobby", page_icon="🛡️")
st.title("🛡️ Context-aware toxicity moderation")
st.caption(f"Each message is judged in its lobby's recent context · API: {API_URL}")

if "transcript" not in st.session_state:
    st.session_state.transcript = []

with st.sidebar:
    st.header("Mock lobby")
    speaker = st.selectbox("Send as", SPEAKERS)
    if st.button("Run scripted context demo"):
        for demo_speaker, demo_message in SCRIPTED_DEMO:
            _send(demo_speaker, demo_message)
    if st.button("Clear lobby"):
        st.session_state.transcript = []

# Handle input before rendering the transcript (st.chat_input stays pinned to
# the bottom) so the new message appears without an explicit rerun.
if prompt := st.chat_input("Type a message…"):
    _send(speaker, prompt)

for entry in st.session_state.transcript:
    verdict = entry["verdict"]
    with st.chat_message(entry["speaker"]):
        if "error" in verdict:
            st.markdown(f"**{entry['speaker']}:** {entry['message']}")
            st.error(f"API error: {verdict['error']}")
            continue
        label = verdict["label"]
        toxic = label in TOXIC_LABELS
        flag = "🚩 " if toxic else ""
        text = f":red[{entry['message']}]" if toxic else entry["message"]
        st.markdown(f"{flag}**{entry['speaker']}:** {text}")
        st.caption(f"{LABEL_NAMES.get(label, label)} · {verdict['latency_ms']:.0f} ms")

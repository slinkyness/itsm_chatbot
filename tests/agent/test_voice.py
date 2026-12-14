"""
tests/agent/test_voice.py
───────────────────────────
agent/voice.py's seam: the stub provider's round trip, the fail-closed provider choice, a voice
turn through the compiled graph against its text twin, and the text path left as it was when no
provider is configured (agent/graph.py then never imports agent/voice.py).
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from agent.checkpointer import state_serde
from agent.graph import INTERRUPT_BEFORE, build_graph
from agent.state import _append_turns
from agent.voice import STUB_AUDIO_SCHEME, VoiceError, get_provider
from src.config.app import _load, cfg
from src.schema.app import ConversationTurn
from src.schema.app_config import VoiceConfig
from tests.agent._shared import HIGH_CONFIDENCE, LONG_MESSAGE
from tests.conftest import checked

REPO = Path(__file__).resolve().parents[2]
AUDIO_REF = "fixture://ticket-001.wav"


def _fixture(tmp_path: Path, mapping: dict[str, str]) -> Path:
    path = tmp_path / "voice_stub.json"
    path.write_text(json.dumps(mapping), encoding="utf-8")
    return path


def _text_turn(message: str, timestamp: str) -> ConversationTurn:
    return ConversationTurn(timestamp=timestamp, speaker="user", message=message)


def _voice_turn(audio_ref: str, timestamp: str) -> ConversationTurn:
    return ConversationTurn(timestamp=timestamp, speaker="user", message="", modality="voice", audio_ref=audio_ref)


def test_stub_provider_round_trip(tmp_path):
    violations: list[str] = []
    transcript = LONG_MESSAGE
    provider = get_provider(VoiceConfig(provider="stub", stub_fixtures=str(_fixture(tmp_path, {AUDIO_REF: transcript}))))
    with checked(violations, "transcript_from_fixture"):
        got = provider.speech_to_text(AUDIO_REF, language="en")
        if got != transcript:
            violations.append(f"transcript_from_fixture: expected the fixture's transcript {transcript!r}, got {got!r}")
    with checked(violations, "speech_reference_is_deterministic"):
        first, second = provider.text_to_speech(transcript, language="de"), provider.text_to_speech(transcript, language="de")
        if first != second:
            violations.append(f"speech_reference_is_deterministic: the same text gave {first!r} and {second!r}")
        if not first.startswith(f"{STUB_AUDIO_SCHEME}de/"):
            violations.append(f"speech_reference_is_deterministic: expected a {STUB_AUDIO_SCHEME}de/ reference, got {first!r}")
    with checked(violations, "speech_reference_depends_on_text"):
        other = provider.text_to_speech(transcript + " again", language="de")
        if other == provider.text_to_speech(transcript, language="de"):
            violations.append(f"speech_reference_depends_on_text: two texts share the reference {other!r}")
    with checked(violations, "unknown_audio_reference_refused"):
        try:
            provider.speech_to_text("fixture://unknown.wav")
            violations.append("unknown_audio_reference_refused: an audio reference absent from the fixture must raise VoiceError")
        except VoiceError:
            pass
    assert not violations, "\n".join(violations)


def test_unknown_or_missing_provider_fails_closed(tmp_path):
    violations: list[str] = []
    with checked(violations, "unknown_provider_refused_by_get_provider"):
        try:
            get_provider(VoiceConfig(provider="whisper"))
            violations.append("unknown_provider_refused_by_get_provider: an unknown provider must raise ValueError")
        except ValueError:
            pass
    with checked(violations, "voice_off_refused_by_get_provider"):
        try:
            get_provider(VoiceConfig(provider=""))
            violations.append("voice_off_refused_by_get_provider: provider '' (voice off) must raise VoiceError")
        except VoiceError:
            pass
    with checked(violations, "stub_without_fixture_refused"):
        try:
            get_provider(VoiceConfig(provider="stub", stub_fixtures=""))
            violations.append("stub_without_fixture_refused: the stub without a fixture file must raise VoiceError")
        except VoiceError:
            pass
    with checked(violations, "unknown_provider_refused_by_config_loader"):
        example = (REPO / "config.yaml.example").read_text(encoding="utf-8")
        assert 'provider: ""\n  stub_fixtures' in example, "config.yaml.example must carry the voice block"
        bad = tmp_path / "config.yaml"
        bad.write_text(example.replace('provider: ""\n  stub_fixtures', 'provider: "whisper"\n  stub_fixtures'), encoding="utf-8")
        try:
            _load(bad)
            violations.append("unknown_provider_refused_by_config_loader: voice.provider 'whisper' must raise ValueError")
        except ValueError:
            pass
    assert not violations, "\n".join(violations)


def test_text_path_unchanged_without_provider():
    violations: list[str] = []
    with checked(violations, "voice_module_not_imported_by_text_graph"):
        env = {**os.environ, "ITSM_CONFIG": "config.yaml.example", "PYTHONPATH": str(REPO)}
        probe = "import sys; from agent.graph import build_graph; build_graph(); print('agent.voice' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", probe], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
        if out.returncode != 0 or out.stdout.strip().splitlines()[-1:] != ["False"]:
            violations.append(
                "voice_module_not_imported_by_text_graph: with voice.provider '' building the graph must not import "
                f"agent.voice; rc={out.returncode}, stdout={out.stdout[-200:]!r}, stderr={out.stderr[-300:]!r}"
            )
    with checked(violations, "text_turns_appended_as_before"):
        a, b, c = (_text_turn(m, f"2026-11-13T10:0{i}:00") for i, m in enumerate(("first", "", "third")))
        for left, right in (([], [a]), ([a], [b]), ([a, b], [c, a]), (None, None), ([a], None)):
            expected = [*(left or []), *(right or [])]
            got = _append_turns(left, right)
            if got != expected:
                violations.append(f"text_turns_appended_as_before: {left!r} + {right!r} gave {got!r}")
    with checked(violations, "voice_transcript_fills_in_its_turn"):
        empty = _voice_turn(AUDIO_REF, "2026-11-13T10:05:00")
        filled = empty.model_copy(update={"message": LONG_MESSAGE})
        bot = ConversationTurn(timestamp="2026-11-13T10:05:01", speaker="bot", message="Thanks")
        got = _append_turns([empty], [filled, bot])
        if got != [filled, bot]:
            violations.append(f"voice_transcript_fills_in_its_turn: expected the transcript to replace its turn, got {got!r}")
    assert not violations, "\n".join(violations)


async def _nodes_until_pause(graph, payload: dict, thread: str) -> tuple[list[str], dict]:
    config = {"configurable": {"thread_id": thread}}
    names: list[str] = []
    async for update in graph.astream(payload, config, stream_mode="updates"):
        names += [name for name in update if not name.startswith("__")]
    return names, (await graph.aget_state(config)).values


async def test_voice_turn_takes_the_text_twins_path(
    tmp_path, monkeypatch, patched_predict_ticket_fixed, patched_knowledge_and_tickets
):
    violations: list[str] = []
    patched_predict_ticket_fixed(HIGH_CONFIDENCE)
    stamp = datetime.now(timezone.utc).isoformat()
    compile_ = lambda: build_graph().compile(checkpointer=MemorySaver(serde=state_serde()), interrupt_before=INTERRUPT_BEFORE)  # noqa: E731
    text_graph = compile_()
    voice_config = VoiceConfig(provider="stub", stub_fixtures=str(_fixture(tmp_path, {AUDIO_REF: LONG_MESSAGE})))
    monkeypatch.setattr(cfg, "voice", voice_config)
    voice_graph = compile_()
    provider = get_provider(voice_config)

    text_nodes, text_state = await _nodes_until_pause(
        text_graph, {"chat_log": [_text_turn(LONG_MESSAGE, stamp)], "session_id": "voice-text"}, "voice-text")
    voice_nodes, voice_state = await _nodes_until_pause(
        voice_graph, {"chat_log": [_voice_turn(AUDIO_REF, stamp)], "session_id": "voice-voice"}, "voice-voice")

    with checked(violations, "same_node_sequence"):
        if voice_nodes != text_nodes or not text_nodes:
            violations.append(f"same_node_sequence: text {text_nodes!r}, voice {voice_nodes!r}")
    with checked(violations, "transcript_written_to_chat_log"):
        users = [t for t in voice_state["chat_log"] if t.speaker == "user"]
        if [(t.message, t.modality, t.audio_ref) for t in users] != [(LONG_MESSAGE, "voice", AUDIO_REF)]:
            violations.append(f"transcript_written_to_chat_log: expected one transcribed voice turn, got {users!r}")
    with checked(violations, "same_reply_text"):
        if voice_state.get("agent_message") != text_state.get("agent_message"):
            violations.append(
                f"same_reply_text: text {text_state.get('agent_message')!r}, voice {voice_state.get('agent_message')!r}")
    with checked(violations, "reply_audio_only_in_voice"):
        message = voice_state.get("agent_message")
        expected = provider.text_to_speech(message, language=voice_state.get("detected_language")) if message else None
        if voice_state.get("agent_audio_ref") != expected:
            violations.append(f"reply_audio_only_in_voice: expected {expected!r}, got {voice_state.get('agent_audio_ref')!r}")
        if text_state.get("agent_audio_ref") is not None:
            violations.append(f"reply_audio_only_in_voice: the text conversation got {text_state.get('agent_audio_ref')!r}")
    assert not violations, "\n".join(violations)

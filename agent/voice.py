"""
voice.py: the seam for a voice mode of the assistant, with a deterministic stub provider.

What exists: a provider interface (speech to text: an audio reference in, a transcript out; text
to speech: a text in, an audio reference out), one provider, "stub", backed by a JSON fixture
file and a hash (no speech model, no network, no audio is decoded or produced), and two node
wrappers that agent/graph.py applies only when config.yaml names a provider (cfg.voice):

  with_voice_input   wraps clarification_node. When the newest user turn is a voice turn
                     (ConversationTurn.modality == "voice") with an audio_ref and no text yet, it
                     transcribes the audio_ref and hands clarification_node the turn with its
                     transcript, which is also written back to chat_log (the reducer in
                     agent/state.py replaces the empty voice turn by its transcribed copy). Every
                     other turn passes through unchanged.
  with_voice_output  wraps each node that sets agent_message. In a conversation whose newest
                     user turn is a voice turn it adds AgentState.agent_audio_ref, the audio
                     reference of the reply as it was finally worded (after translation).

What does not exist: a real speech provider (which ASR and TTS provider, and which audio
formats, is still an open decision), audio storage behind audio_ref, and a voice route
in the chat API (agent/chat.py builds text turns only). With cfg.voice.provider "" (the default)
agent/graph.py compiles exactly the text graph and never imports this module.

An unknown provider fails closed: src/config/app.py refuses it when config.yaml is read, and
get_provider refuses it when cfg is patched in-process.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Callable, Optional, Protocol

from src.schema.app import ConversationTurn
from src.schema.app_config import VoiceConfig

STUB_PROVIDER = "stub"
STUB_AUDIO_SCHEME = "stub-tts://"


class VoiceError(RuntimeError):
    """A voice turn that cannot be handled: voice mode off, an audio reference the provider
    does not know, or an empty transcript. Never swallowed: a voice turn is not guessed at."""


class VoiceProvider(Protocol):
    """What a speech provider gives the graph."""

    def speech_to_text(self, audio_ref: str, *, language: Optional[str] = None) -> str:
        """The transcript of the audio behind `audio_ref`."""

    def text_to_speech(self, text: str, *, language: Optional[str] = None) -> str:
        """An audio reference for `text` spoken (never raw audio bytes)."""


class StubVoiceProvider:
    """Deterministic stand-in for a speech provider: transcripts are looked up in a fixture file
    ({audio_ref: transcript}); a reply's audio reference is a hash of its text and language, so
    the same reply always gets the same reference. No model, no I/O beyond reading the fixture."""

    def __init__(self, fixtures: dict[str, str]) -> None:
        self._fixtures = dict(fixtures)

    @classmethod
    def from_file(cls, path: str | Path) -> "StubVoiceProvider":
        """Load the fixture file named by cfg.voice.stub_fixtures (a JSON object of strings)."""
        if not path:
            raise VoiceError("voice.provider is 'stub' but voice.stub_fixtures names no fixture file")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            raise VoiceError(f"{path}: the stub fixture file must be a JSON object of strings")
        return cls(data)

    def speech_to_text(self, audio_ref: str, *, language: Optional[str] = None) -> str:
        """The fixture's transcript for `audio_ref`; an unknown reference raises VoiceError."""
        try:
            transcript = self._fixtures[audio_ref]
        except KeyError:
            raise VoiceError(f"stub voice provider: no transcript for audio_ref {audio_ref!r}") from None
        if not transcript.strip():
            raise VoiceError(f"stub voice provider: empty transcript for audio_ref {audio_ref!r}")
        return transcript

    def text_to_speech(self, text: str, *, language: Optional[str] = None) -> str:
        """stub-tts://<language or 'und'>/<first 16 hex digits of sha256(text)>."""
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return f"{STUB_AUDIO_SCHEME}{language or 'und'}/{digest}"


def get_provider(config: Optional[VoiceConfig] = None) -> VoiceProvider:
    """The provider cfg.voice (or `config`) names. Voice mode off ("") raises VoiceError; an
    unknown name raises ValueError (fail closed, as src/config/app.py does when loading)."""
    if config is None:
        from src.config.app import cfg  # pylint: disable=import-outside-toplevel

        config = cfg.voice
    if not config.provider:
        raise VoiceError("voice mode is off (voice.provider is empty)")
    if config.provider == STUB_PROVIDER:
        return StubVoiceProvider.from_file(config.stub_fixtures)
    raise ValueError(f"unknown voice provider {config.provider!r}; known: {STUB_PROVIDER!r}")


def _newest_user_turn(chat_log: list) -> tuple[int, Optional[ConversationTurn]]:
    for index in range(len(chat_log) - 1, -1, -1):
        turn = chat_log[index]
        if getattr(turn, "speaker", None) == "user":
            return index, turn
    return -1, None


def is_voice_turn(turn: object) -> bool:
    """True for a ConversationTurn that came in by voice."""
    return getattr(turn, "modality", "text") == "voice"


async def _call(fn: Callable, state: dict) -> dict:
    result = fn(state)
    if asyncio.iscoroutine(result):
        result = await result
    return result


def with_voice_input(fn: Callable, provider: VoiceProvider) -> Callable:
    """Wrap clarification_node: transcribe the newest user turn when it is an untranscribed voice
    turn (see the module docstring); any other turn reaches `fn` untouched."""

    async def _wrapper(state: dict) -> dict:
        chat_log = list(state.get("chat_log") or [])
        index, turn = _newest_user_turn(chat_log)
        if turn is None or not is_voice_turn(turn) or not turn.audio_ref or turn.message.strip():
            return await _call(fn, state)
        transcript = provider.speech_to_text(turn.audio_ref, language=state.get("detected_language"))
        transcribed = turn.model_copy(update={"message": transcript})
        chat_log[index] = transcribed
        result = await _call(fn, {**state, "chat_log": chat_log})
        # Written back through chat_log's reducer, which replaces the empty voice turn.
        return {**result, "chat_log": [transcribed, *(result.get("chat_log") or [])]}

    return _wrapper


def with_voice_output(fn: Callable, provider: VoiceProvider) -> Callable:
    """Wrap a node that sets agent_message: in a voice conversation, add agent_audio_ref for the
    reply. Outside a voice conversation, and for a result without agent_message, the result is
    returned unchanged."""

    async def _wrapper(state: dict) -> dict:
        result = await _call(fn, state)
        message = result.get("agent_message")
        _, turn = _newest_user_turn(list(state.get("chat_log") or []))
        if not message or not is_voice_turn(turn):
            return result
        language = result.get("detected_language") or state.get("detected_language")
        return {**result, "agent_audio_ref": provider.text_to_speech(message, language=language)}

    return _wrapper


def voice_wrappers(config: Optional[VoiceConfig] = None) -> tuple[Callable, Callable]:
    """(input wrapper, output wrapper) bound to the configured provider, for agent/graph.py;
    resolving the provider here makes a misconfigured voice mode fail when the graph is built."""
    provider = get_provider(config)
    return (lambda fn: with_voice_input(fn, provider)), (lambda fn: with_voice_output(fn, provider))

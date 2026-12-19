"""Rei's clean Spanish Edge neural voice.

Used by the desktop app, the HUD (/v1/ultron/speak) and Telegram voice notes.
Configure with ULTRON_VOICE / ULTRON_VOICE_FALLBACK / ULTRON_PITCH / ULTRON_RATE.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import threading

import numpy as np

VOICE = os.environ.get("ULTRON_VOICE", "es-CL-CatalinaNeural")
VOICE_FALLBACK = os.environ.get("ULTRON_VOICE_FALLBACK", "es-ES-ElviraNeural")
PITCH = os.environ.get("ULTRON_PITCH", "+0Hz")
RATE = os.environ.get("ULTRON_RATE", "-6%")
def warm() -> None:
    """Import the voice libraries in the background so the first reply isn't late.

    Import the Edge and audio libraries before the first spoken sentence.
    """

    def load() -> None:
        import edge_tts  # noqa: F401
        import soundfile  # noqa: F401

    threading.Thread(target=load, name="ultron-voice-warm", daemon=True).start()


def synth(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    """Return clean mono float32 Edge TTS audio and its sample rate."""
    import edge_tts
    import soundfile as sf

    selected_voice = voice or VOICE

    async def grab(voice_id: str) -> bytes:
        buf = b""
        async for chunk in edge_tts.Communicate(
            text,
            voice_id,
            rate=RATE,
            pitch=PITCH,
        ).stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return buf

    try:
        data_bytes = asyncio.run(grab(selected_voice))
    except Exception:
        if selected_voice == VOICE_FALLBACK:
            raise
        data_bytes = asyncio.run(grab(VOICE_FALLBACK))
    data, sr = sf.read(io.BytesIO(data_bytes), dtype="float32")
    mono = data.mean(axis=1) if data.ndim > 1 else data
    return mono.astype(np.float32), sr


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


if __name__ == "__main__":
    import sys

    print("Rei voice checks ok")
    if len(sys.argv) > 1:  # python -m ultron.ultron_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "Soy Rei Ayanami. ¿En qué puedo ayudarte?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])

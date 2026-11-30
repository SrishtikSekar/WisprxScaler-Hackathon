import asyncio
import base64
import struct
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from app.agents import MockProvider
from app.storage import Store
from app.voice import Voice


@pytest.mark.parametrize("tts_status", [200, 500])
def test_voice_returns_speech_or_preserves_text_turn(tmp_path, tts_status):
    wav = (Path(__file__).parent / "fixtures" / "silence.wav").read_bytes()
    streamed_wav = bytearray(wav)
    struct.pack_into("<I", streamed_wav, 4, 2_000_000_036)
    struct.pack_into("<I", streamed_wav, 40, 2_000_000_000)
    store = Store(str(tmp_path / "voice.sqlite3"))
    session, token = store.create("hi")

    def infer(request):
        assert request.url.path == "/inference"
        return httpx.Response(200, json={"text": "नाली bus stop के पास बह रही है।"})

    def speak(request):
        assert request.url.path == "/tts"
        assert parse_qs(request.content.decode()) == {"text": ["कौन सा राज्य?"]}
        return httpx.Response(tts_status, content=bytes(streamed_wav))

    async def chunks():
        yield wav

    async def run():
        async with (
            httpx.AsyncClient(base_url="http://whisper", transport=httpx.MockTransport(infer)) as whisper,
            httpx.AsyncClient(base_url="http://tts", transport=httpx.MockTransport(speak)) as tts,
        ):
            voice = Voice(store, MockProvider(), "mock", whisper, tts)
            return await voice.turn(session.id, token, 0, chunks(), "audio/wav")

    result = asyncio.run(run())
    assert result["next_question"] == "कौन सा राज्य?"
    assert result["draft"]["category"] == "drainage"
    assert result["revision"] == store.get(session.id, token).revision == 1
    if tts_status == 200:
        assert result["speech"] == {
            "status": "ready", "content_type": "audio/wav",
            "data_base64": base64.b64encode(wav).decode("ascii"),
        }
    else:
        assert result["speech"] == {"status": "unavailable"}

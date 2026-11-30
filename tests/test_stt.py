import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.agents import MockProvider
from app.config import Settings
from app.main import create_app
from app.storage import Store
from app.voice import Voice

FIXTURES = Path(__file__).parent / "fixtures"
GRIEVANCE = "Sewage is overflowing beside the bus stop."


def test_audio_turn_uses_vad_and_only_saves_transcribed_speech(tmp_path, monkeypatch):
    silence_audio = (FIXTURES / "silence.wav").read_bytes()
    grievance_audio = (FIXTURES / "synthetic-grievance.wav").read_bytes()
    responses = iter(((silence_audio, "   "), (grievance_audio, GRIEVANCE)))

    async def infer(self, path, *, files):
        assert path == "/inference"
        assert files["vad"] == (None, "true")
        assert files["language"] == (None, "en")
        assert files["no_timestamps"] == (None, "false")
        expected_audio, transcript = next(responses)
        assert files["file"] == ("turn.wav", expected_audio, "audio/wav")
        return httpx.Response(200, json={"text": transcript},
                              request=httpx.Request("POST", "http://localhost:8081/inference"))

    monkeypatch.setattr(httpx.AsyncClient, "post", infer)
    app = create_app(Settings(database_path=str(tmp_path / "test.sqlite3"),
                              whisper_url="http://localhost:8081"))
    with TestClient(app) as client:
        session = client.post("/v1/sessions", json={"language": "en"}).json()
        path = f"/v1/sessions/{session['id']}/audio-turns?expected_revision=0"
        headers = {"Authorization": "Bearer " + session["access_token"], "Content-Type": "audio/wav"}
        assert client.post(path, headers=headers, content=b"bad WAV").status_code == 422
        silence = client.post(path, headers=headers, content=silence_audio)
        assert silence.status_code == 422
        assert silence.json()["detail"]["code"] == "no_speech"
        speech = client.post(path, headers=headers, content=grievance_audio)
        assert speech.status_code == 200
        assert speech.json()["revision"] == 1
        assert speech.json()["transcript"] == GRIEVANCE
        assert speech.json()["draft"]["category"] == "drainage"
        assert speech.json()["draft"]["common"]["description"] == GRIEVANCE
        assert speech.json()["next_question"] == "Which state is this in?"
        assert client.post(path, headers=headers, content=grievance_audio).status_code == 409


@pytest.mark.parametrize(("outcome", "expected_status"), [
    ("speech", 200),
    ("whisper_failure", 502),
    ("concurrent_edit", 409),
])
def test_voice_handles_benchmark_audio(tmp_path, outcome, expected_status):
    # First four seconds of the speech-29s.wav clip used by the whisper.cpp CPU benchmark.
    audio = (FIXTURES / "benchmark-speech.wav").read_bytes()
    store = Store(str(tmp_path / "voice.sqlite3"))
    session, token = store.create("en")

    async def infer(request):
        assert request.url.path == "/inference"
        body = await request.aread()
        assert audio in body
        assert b'name="audio_ctx"\r\n\r\n300\r\n' in body
        if outcome == "whisper_failure":
            return httpx.Response(500)
        if outcome == "concurrent_edit":
            edited = store.get(session.id, token)
            edited.draft.common.description = "A newer edit"
            edited.revision += 1
            store.save(edited, session.revision)
        return httpx.Response(200, json={"text": "Good morning. This Tuesday is election day."})

    async def chunks():
        yield audio[:4096]
        yield audio[4096:]

    async def run():
        async with httpx.AsyncClient(base_url="http://localhost:8081",
                                     transport=httpx.MockTransport(infer)) as whisper:
            voice = Voice(store, MockProvider(), "mock", whisper)
            return await voice.turn(session.id, token, session.revision, chunks(), "audio/wav")

    if outcome == "speech":
        result = asyncio.run(run())
        assert result["route"]["needs_clarification"]
        assert result["revision"] == 1
        assert store.get(session.id, token).turns[0].text == result["transcript"]
    else:
        with pytest.raises(HTTPException) as error:
            asyncio.run(run())
        assert error.value.status_code == expected_status
        saved = store.get(session.id, token)
        assert saved.turns == []
        if outcome == "concurrent_edit":
            assert saved.revision == 1 and saved.draft.common.description == "A newer edit"
        else:
            assert saved.revision == 0

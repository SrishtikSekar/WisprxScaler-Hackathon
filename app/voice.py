"""Run a finalized audio utterance through STT and the conversation agent."""
from asyncio import Lock
from collections.abc import AsyncIterable

import httpx
from fastapi import HTTPException
from pydantic import ValidationError

from app.conversation import apply_turn, load_turn, public_view
from app.models import TurnRequest
from app.storage import Store
from app.stt import read_wav, transcribe
from app.tts import synthesize


class Voice:
    def __init__(self, store: Store, provider, provider_name: str,
                 whisper: httpx.AsyncClient | None = None, tts: httpx.AsyncClient | None = None):
        self.store = store
        self.provider = provider
        self.provider_name = provider_name
        self.whisper = whisper
        self.tts = tts
        self.inference_lock = Lock()
        self.synthesis_lock = Lock()

    async def turn(self, session_id: str, token: str, expected_revision: int,
                   chunks: AsyncIterable[bytes], content_type: str) -> dict:
        session = load_turn(self.store, session_id, token, expected_revision)
        if self.whisper is None:
            raise HTTPException(503, "Speech recognition is disabled")
        audio, frames = await read_wav(chunks, content_type)
        transcript = await transcribe(self.whisper, self.inference_lock, audio, frames, session.language)
        if not transcript:
            raise HTTPException(422, {"code": "no_speech", "message": "No speech transcribed"})
        try:
            request = TurnRequest(expected_revision=expected_revision, text=transcript)
        except ValidationError as error:
            raise HTTPException(422, "Transcript exceeds the turn length limit") from error
        # Another request may have edited the session while recognition was running.
        session = load_turn(self.store, session_id, token, expected_revision)
        session = await apply_turn(self.store, session, request, self.provider)
        result = public_view(session, self.provider_name)
        result["transcript"] = request.text
        if self.tts is not None:
            speech = " ".join(filter(None, (result["safety_message"], result["next_question"])))
            result["speech"] = await synthesize(self.tts, self.synthesis_lock, speech)
        return result

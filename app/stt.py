"""Bounded WAV input and local whisper.cpp inference."""
import io
import wave
from asyncio import Lock
from collections.abc import AsyncIterable

import httpx
from fastapi import HTTPException

from app.models import Language

SAMPLE_RATE = 16_000
MAX_FRAMES = 30 * SAMPLE_RATE
MAX_WAV_BYTES = MAX_FRAMES * 2 + 4096


async def read_wav(chunks: AsyncIterable[bytes], content_type: str) -> tuple[bytes, int]:
    content_type = content_type.partition(";")[0].strip().lower()
    if content_type != "audio/wav":
        raise HTTPException(415, "Send an audio/wav request body")

    audio = bytearray()
    async for chunk in chunks:
        if len(audio) + len(chunk) > MAX_WAV_BYTES:
            raise HTTPException(413, "Audio turns are limited to 30 seconds")
        audio.extend(chunk)

    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
                raise HTTPException(422, "Audio must be mono 16 kHz 16-bit PCM WAV")
            frames = wav.getnframes()
            if frames > MAX_FRAMES:
                raise HTTPException(413, "Audio turns are limited to 30 seconds")
            if not frames or len(wav.readframes(frames)) != frames * 2:
                raise HTTPException(422, "WAV audio is empty or incomplete")
    except (wave.Error, EOFError) as error:
        raise HTTPException(422, "Invalid PCM WAV audio") from error
    return bytes(audio), frames


async def transcribe(client: httpx.AsyncClient, lock: Lock, audio: bytes, frames: int, language: Language) -> str:
    # Match the neighboring CPU benchmark: 50 encoder positions per second plus two seconds of padding.
    frames_per_position = SAMPLE_RATE // 50
    audio_ctx = min(1500, (frames + frames_per_position - 1) // frames_per_position + 100)
    # whisper-server serializes inference. Bound work here so requests do not pile up there.
    if lock.locked():
        raise HTTPException(503, "Speech recognition is busy", headers={"Retry-After": "1"})
    async with lock:
        try:
            response = await client.post("/inference", files={
                "file": ("turn.wav", audio, "audio/wav"),
                "vad": (None, "true"),
                "language": (None, language),
                "audio_ctx": (None, str(audio_ctx)),
                "vad_samples_overlap": (None, "0"),
                "response_format": (None, "json"),
                # Segment timestamps help Whisper stop decoding short clips. JSON returns text only.
                "no_timestamps": (None, "false"),
                "best_of": (None, "1"),
                "beam_size": (None, "1"),
                "temperature_inc": (None, "0"),
            })
            response.raise_for_status()
            transcript = response.json()
        except httpx.RequestError as error:
            raise HTTPException(503, "Speech recognition is unavailable") from error
        except (httpx.HTTPStatusError, ValueError) as error:
            raise HTTPException(502, "Speech recognition failed") from error

    if not isinstance(transcript, dict) or not isinstance(transcript.get("text"), str):
        raise HTTPException(502, "Invalid speech recognition response")
    return transcript["text"].strip()

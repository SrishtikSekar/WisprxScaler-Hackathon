"""Generate a spoken reply through the local Pocket TTS server."""
import base64
import struct
from asyncio import Lock, timeout

import httpx

MAX_REPLY_BYTES = 2 * 1024 * 1024


async def synthesize(client: httpx.AsyncClient, lock: Lock, text: str) -> dict[str, str]:
    # Keep one CPU synthesis active. A busy server can still return the saved text turn.
    if lock.locked():
        return {"status": "busy"}
    async with lock:
        try:
            wav = bytearray()
            async with timeout(15), client.stream("POST", "/tts", data={"text": text}) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    if len(wav) + len(chunk) > MAX_REPLY_BYTES:
                        return {"status": "unavailable"}
                    wav.extend(chunk)
        except (httpx.HTTPError, TimeoutError):
            return {"status": "unavailable"}
    if (len(wav) <= 44 or len(wav) % 2 or wav[:4] != b"RIFF"
            or wav[8:16] != b"WAVEfmt " or wav[36:40] != b"data"):
        return {"status": "unavailable"}
    # Pocket TTS writes placeholder sizes for streaming. The API returns a complete WAV file.
    struct.pack_into("<I", wav, 4, len(wav) - 8)
    struct.pack_into("<I", wav, 40, len(wav) - 44)
    return {"status": "ready", "content_type": "audio/wav", "data_base64": base64.b64encode(wav).decode("ascii")}

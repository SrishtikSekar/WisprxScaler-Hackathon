# Run the voice-to-voice pipeline

A voice turn sends one finished recording to the API. Silero VAD filters silence, whisper.cpp transcribes the speech, the text agent updates the grievance draft, and Multilingual Pocket TTS reads the next question. The API returns both the transcript and the spoken reply.

## 1. Start the local services

Run these commands from the repo root on Linux. For the first launch, have network access, a C/C++ compiler, Make, `uv`, `curl`, `tar`, `flock`, `sha256sum`, and `ffmpeg` available. The STT launcher also needs CMake or `python3 -m pip` to install it locally. The launchers download the models and cache them in `build/stt/` and `build/tts/`. Keep both speech servers on loopback.

In terminal 1, start CPU speech recognition. The first launch downloads the 1.08 GB mixed-calibrated Large V3 Q5_0 model from Hugging Face and verifies its checksum. Later launches use the local copy. [GL3MON Whisper model](https://huggingface.co/GL3MON/whisper-large-v3-code-switch-lora)

```bash
./scripts/stt.sh
```

In terminal 2, start CPU speech synthesis:

```bash
./scripts/tts.sh
```

The TTS launcher installs Python 3.12 if needed, installs Pocket TTS and CPU-only PyTorch in its own virtual environment, downloads the pinned multilingual checkpoint, and prepares the default voice sample. First launch can take several minutes. Wait for the two startup logs to show ports 8081 and 8082 before starting the demo. The default thread counts are 12 for STT and 2 for TTS. To change them, set `WHISPER_THREADS` or `POCKET_TTS_THREADS` when launching the corresponding service.

In terminal 3, install the API dependencies and run the API with the local mock agent:

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock.txt
AI_PROVIDER=mock \
  WHISPER_URL=http://127.0.0.1:8081 \
  POCKET_TTS_URL=http://127.0.0.1:8082 \
  .venv/bin/python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

For persistent settings, enter the same values in your `.env` using [.env.example](../.env.example) as a reference. If you change the speech ports with `WHISPER_PORT` or `POCKET_TTS_PORT`, update the corresponding API URLs.

## 2. Send a sample turn and play the reply

Run this in terminal 4. It sends the included synthetic sewage complaint and writes the spoken reply to `data/voice-demo/reply.wav`.

```bash
.venv/bin/python - tests/fixtures/synthetic-grievance.wav data/voice-demo/reply.wav <<'PY'
import base64
from pathlib import Path
import sys

import httpx

source, destination = map(Path, sys.argv[1:])
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=60, trust_env=False) as api:
    session = api.post("/v1/sessions", json={"language": "en"}).raise_for_status().json()
    reply = api.post(
        f"/v1/sessions/{session['id']}/audio-turns",
        params={"expected_revision": session["revision"]},
        headers={"Authorization": f"Bearer {session['access_token']}", "Content-Type": "audio/wav"},
        content=source.read_bytes(),
    ).raise_for_status().json()

print("Transcript:", reply["transcript"])
print("Next question:", reply["next_question"])
print("Revision:", reply["revision"])
speech = reply.get("speech", {})
if speech.get("status") != "ready":
    raise SystemExit(f"Speech status: {speech.get('status', 'disabled')}")
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_bytes(base64.b64decode(speech["data_base64"], validate=True))
print("Reply WAV:", destination)
PY
```

The mock agent should route the complaint to drainage and ask “Which state is this in?” Open the WAV in an audio player or run `ffplay -autoexit data/voice-demo/reply.wav` if FFplay is installed.

## 3. Send your own audio and continue the conversation

Record one utterance at a time, then send a mono WAV with 16 kHz, 16-bit PCM and a maximum duration of 30 seconds. Convert a recording with:

```bash
ffmpeg -i recording.webm -ac 1 -ar 16000 -c:a pcm_s16le turn.wav
```

- Create a session once and retain its ID, bearer token, and revision. Use `en`, `hi`, `ta`, or `ml` for the session language. That sets the next-question language and gives Whisper its primary-language hint.
- For each recording, send `POST /v1/sessions/{id}/audio-turns?expected_revision={revision}` with the WAV bytes and `Content-Type: audio/wav`. After a successful response use its revision for the next turn.
- Play the base64-decoded `speech.data_base64` when `speech.status` is `ready`. It is a complete mono, 24 kHz WAV. The spoken reply includes the safety message when present, followed by the next question.
- On HTTP 422 with `detail.code=no_speech`, record again using the same revision. On HTTP 409, fetch the session to get its current revision. On HTTP 503 with a `Retry-After` header, wait before retrying recognition.
- If the turn succeeds with `speech.status` of `busy` or `unavailable`, display `next_question` and advance to the returned revision. The draft update has already been saved. If `speech` is absent, check `POCKET_TTS_URL` and restart the API after configuring it.

The audio turn updates the draft and returns the next prompt. Filing still uses the explicit confirmation flow described in the [backend design](BACKEND_DESIGN.md#12-voice-teammate-integration).

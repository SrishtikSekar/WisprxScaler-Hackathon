"""Opt-in live check using fictional data and a temporary database.

    python examples/check_live.py
    python examples/check_live.py --force-fallback

The second command simulates a failed Gemini call and contacts real Groq.
Both commands can incur model usage. No credentials are printed.
"""
import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import FallbackProvider, GroqProvider, ProviderError
from app.config import Settings
from app.main import create_app


class UnavailablePrimary:
    async def generate(self, instruction, data, schema):
        raise ProviderError("Simulated primary outage", code="ai_unavailable", status_code=503, retryable=True)


async def check(force_fallback: bool) -> int:
    settings = Settings.from_env()
    if settings.provider != "gemini":
        print("Set AI_PROVIDER=gemini to run a live model check.")
        return 1
    if force_fallback and not settings.groq_key:
        print("Set GROQ_API_KEY before testing live fallback.")
        return 1
    provider = FallbackProvider(UnavailablePrimary(), GroqProvider(settings)) if force_fallback else None
    with tempfile.TemporaryDirectory(prefix="civic-live-check-") as temp:
        app = create_app(replace(settings, database_path=str(Path(temp) / "check.sqlite3")), provider)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://live-check") as client:
            response = await client.post("/v1/sessions", json={"language": "en"})
            response.raise_for_status()
            session = response.json()
            headers = {"Authorization": "Bearer " + session["access_token"]}
            url = "/v1/sessions/" + session["id"]
            response = await client.post(url + "/turns", headers=headers, json={
                "expected_revision": 0,
                "text": "A drain has been overflowing for two days at Sample Street bus stop, Sample Nagar, "
                        "Example Municipality, Example District, Tamil Nadu. Sewage is not entering homes. "
                        "Nobody is in immediate danger.",
            })
            if response.status_code != 200:
                print(json.dumps({"result": "failed", "http_status": response.status_code,
                                  "error": response.json()}, indent=2))
                return 1
            draft = response.json()
            if draft["draft"]["category"] != "drainage" or draft["state"] != "ready":
                print(json.dumps({"result": "needs_clarification", "category": draft["draft"]["category"],
                                  "missing_fields": draft["missing_fields"], "next_question": draft["next_question"]}))
                return 1
            # Authorize storage and filing of the fixed fictional fixture only.
            request = {"expected_revision": draft["revision"], "confirmed": True, "consent_to_store": True}
            response = await client.post(url + "/submit", headers=headers, json=request)
            response.raise_for_status()
            grievance = response.json()
            repeated = await client.post(url + "/submit", headers=headers, json=request)
            repeated.raise_for_status()
            assert repeated.json()["tracking_id"] == grievance["tracking_id"]
            tracked = await client.get("/v1/grievances/" + grievance["tracking_id"], headers=headers)
            tracked.raise_for_status()
            assert tracked.json()["status"] == "registered"
            print(json.dumps({"result": "passed", "mode": "forced_groq_fallback" if force_fallback else "configured_providers",
                              "category": draft["draft"]["category"], "ready": True,
                              "simulated_filing": True, "duplicate_protection": True, "tracking": True}))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-fallback", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(check(args.force_fallback)))

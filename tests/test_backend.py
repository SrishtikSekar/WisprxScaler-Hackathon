import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.agents import GeminiProvider, ProviderError
from app.config import Settings
from app.main import create_app
from app.models import Category, Route
from app.templates import DETAILS, extraction_model


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(database_path=str(tmp_path / "test.sqlite3"),
                                       operator_key="test-operator"))) as client:
        yield client


def start(client, language="en"):
    response = client.post("/v1/sessions", json={"language": language})
    assert response.status_code == 201
    body = response.json()
    return body, {"Authorization": "Bearer " + body["access_token"]}


def complete_draft(category="drainage"):
    details = {
        "drainage": {"issue_type": "overflow", "sewage_entering_homes": False},
        "water": {"issue_type": "no_supply", "supply_type": "public_tap"},
        "waste": {"issue_type": "dumping", "waste_type": "mixed"},
        "roads": {"issue_type": "pothole", "road_name": "Sample Road", "traffic_obstruction": False},
        "streetlight": {"issue_type": "not_working", "lights_affected": 2},
        "other": {"issue_type": "Unclear civic responsibility", "requested_help": "Review responsibility"},
    }
    return {"category": category, "common": {
        "description": "Wastewater overflowing beside the bus stop.", "state": "Tamil Nadu",
        "district": "Example District", "local_body": "Example Municipality", "locality": "Sample Nagar",
        "street_or_landmark": "Sample Street bus stop", "duration": "two days", "immediate_danger": False,
    }, "details": details[category]}


def prepare(client, category="drainage"):
    session, headers = start(client)
    response = client.put(f"/v1/sessions/{session['id']}/draft", headers=headers,
                          json={"expected_revision": 0, "draft": complete_draft(category)})
    assert response.status_code == 200
    assert response.json()["state"] == "ready"
    return response.json(), headers


def file_complaint(client):
    session, headers = prepare(client)
    response = client.post(f"/v1/sessions/{session['id']}/submit", headers=headers,
                           json={"expected_revision": session["revision"], "confirmed": True, "consent_to_store": True})
    assert response.status_code == 200
    return session, headers, response.json()


@pytest.mark.parametrize("category", [cat.value for cat in Category])
def test_each_template_can_be_completed_and_filed(client, category):
    session, headers = prepare(client, category)
    body = client.post(f"/v1/sessions/{session['id']}/submit", headers=headers,
                       json={"expected_revision": 1, "confirmed": True, "consent_to_store": True}).json()
    assert body["tracking_id"].startswith("SIM-")
    assert body["draft"]["category"] == category
    assert body["simulated"] is True


def test_catalog_exposes_pydantic_schema_and_explicit_required_fields(client):
    catalog = client.get("/v1/templates").json()
    assert len(catalog) == 6
    assert "details.lights_affected" in catalog[4]["required_fields"]
    assert catalog[0]["details_schema"]["additionalProperties"] is False


def test_missing_false_and_zero_values(client):
    session, headers = start(client)
    draft = complete_draft()
    del draft["common"]["immediate_danger"]
    response = client.put(f"/v1/sessions/{session['id']}/draft", headers=headers,
                          json={"expected_revision": 0, "draft": draft})
    assert response.json()["missing_fields"] == ["common.immediate_danger"]
    assert response.json()["state"] == "collecting"
    assert client.post(f"/v1/sessions/{session['id']}/submit", headers=headers,
                       json={"expected_revision": 1, "confirmed": True, "consent_to_store": True}).status_code == 422


@pytest.mark.parametrize("mutation", ["wrong_field", "negative_count", "bad_enum", "invalid_pin", "blank"])
def test_validation_rejects_invalid_fields(client, mutation):
    session, headers = start(client)
    draft = complete_draft("streetlight")
    if mutation == "wrong_field":
        draft["details"]["sewage_entering_homes"] = False
    elif mutation == "negative_count":
        draft["details"]["lights_affected"] = -1
    elif mutation == "bad_enum":
        draft["details"]["issue_type"] = "overflow"
    elif mutation == "invalid_pin":
        draft["common"]["pincode"] = "123"
    else:
        draft["common"]["locality"] = " "
    assert client.put(f"/v1/sessions/{session['id']}/draft", headers=headers,
                      json={"expected_revision": 0, "draft": draft}).status_code == 422
    assert client.get(f"/v1/sessions/{session['id']}", headers=headers).json()["revision"] == 0


@pytest.mark.parametrize("confirmation", [{}, {"confirmed": False, "consent_to_store": True},
                                         {"confirmed": True, "consent_to_store": False},
                                         {"confirmed": 1, "consent_to_store": True}])
def test_consent_required(client, confirmation):
    session, headers = prepare(client)
    assert client.post(f"/v1/sessions/{session['id']}/submit", headers=headers,
                       json={"expected_revision": 1, **confirmation}).status_code == 422


def test_stale_confirmation_and_idempotent_submission(client):
    session, headers = prepare(client)
    url = f"/v1/sessions/{session['id']}"
    assert client.post(url + "/submit", headers=headers,
                       json={"expected_revision": 0, "confirmed": True, "consent_to_store": True}).status_code == 409
    request = {"expected_revision": 1, "confirmed": True, "consent_to_store": True}
    first = client.post(url + "/submit", headers=headers, json=request).json()
    assert client.post(url + "/submit", headers=headers, json=request).json() == first
    assert client.put(url + "/draft", headers=headers,
                      json={"expected_revision": 2, "draft": complete_draft()}).status_code == 409


def test_owner_isolation(client):
    session, headers, grievance = file_complaint(client)
    _, stranger = start(client)
    url = f"/v1/grievances/{grievance['tracking_id']}"
    assert client.get(url).status_code == 401
    assert client.get(url, headers=stranger).status_code == 404
    assert client.get(url, headers=headers).json()["status"] == "registered"
    view = client.get(f"/v1/sessions/{session['id']}", headers=headers).json()
    assert "token_hash" not in view and "access_token" not in view


def test_resolution_lifecycle_requires_operator_and_evidence(client):
    _, owner, grievance = file_complaint(client)
    url = f"/v1/operator/grievances/{grievance['tracking_id']}/status"
    operator = {"X-Operator-Key": "test-operator"}
    request = {"expected_version": 1, "status": "assigned", "note": "Assigned to demo crew"}
    assert client.post(url, headers=owner, json=request).status_code == 403
    assert client.post(url, headers=operator, json={**request, "status": "closed"}).status_code == 409
    assert client.post(url, headers=operator, json=request).json()["version"] == 2
    assert client.post(url, headers=operator, json=request).status_code == 409
    assert client.post(url, headers=operator, json={"expected_version": 2, "status": "in_progress",
                                                 "note": "Demo inspection started"}).status_code == 200
    request = {"expected_version": 3, "status": "resolved", "note": "Demo work finished"}
    assert client.post(url, headers=operator, json=request).status_code == 422
    request["resolution_evidence"] = "Simulated crew report says drain was cleared"
    assert client.post(url, headers=operator, json=request).status_code == 200
    assert client.post(url, headers=operator, json={"expected_version": 4, "status": "closed", "note": "Reviewed",
                                                 "resolution_evidence": "Demo supervisor inspection"}).status_code == 200
    response = client.post(url, headers=operator, json={"expected_version": 5, "status": "reopened",
                                                       "note": "Citizen reports overflow persists"})
    assert response.json()["status"] == "reopened"
    assert len(response.json()["history"]) == 6


def test_cancel_and_localization(client):
    session, headers = start(client, "ta")
    url = f"/v1/sessions/{session['id']}"
    assert "முதலில்" in session["next_question"]
    assert client.post(url + "/cancel", headers=headers, json={"expected_revision": 0}).json()["state"] == "cancelled"
    assert client.post(url + "/turns", headers=headers,
                       json={"expected_revision": 1, "text": "drain overflow"}).status_code == 409


def test_mock_routing_clarification_and_context(client):
    session, headers = start(client)
    url = f"/v1/sessions/{session['id']}"
    response = client.post(url + "/turns", headers=headers,
                           json={"expected_revision": 0, "text": "எங்க streetல drainage overflow ஆகுது."})
    body = response.json()
    assert body["draft"]["category"] == "drainage"
    assert body["draft"]["common"]["description"] == "எங்க streetல drainage overflow ஆகுது."
    response = client.post(url + "/turns", headers=headers,
                           json={"expected_revision": 1, "text": "two days"})
    assert response.json()["draft"]["category"] == "drainage"
    response = client.post(url + "/turns", headers=headers,
                           json={"expected_revision": 2, "text": "garbage and a pothole"})
    assert response.json()["draft"]["category"] is None
    assert response.json()["state"] == "collecting"


class ScriptedProvider:
    async def route(self, session, text):
        return Route(category="drainage", confidence=0.9, reason="Fixture", needs_clarification=False)

    async def extract(self, session, text, category):
        return extraction_model(category).model_validate({
            "common": {"locality": "Anna Nagar", "ward": "99", "duration": "three days"},
            "details": {"sewage_entering_homes": False},
            "evidence": [{"field": "common.locality", "quote": "Anna Nagar"},
                         {"field": "common.ward", "quote": "ward 99"},
                         {"field": "common.duration", "quote": "three days"},
                         {"field": "details.sewage_entering_homes", "quote": "not entering homes"}],
        })


def test_agent_evidence_gate_and_correction(tmp_path):
    client = TestClient(create_app(Settings(database_path=str(tmp_path / "test.db")), ScriptedProvider()))
    session, headers = prepare(client)
    response = client.post(f"/v1/sessions/{session['id']}/turns", headers=headers,
                           json={"expected_revision": 1,
                                 "text": "Correction: Anna Nagar, three days, not entering homes"})
    body = response.json()
    assert body["draft"]["common"]["locality"] == "Anna Nagar"
    assert body["draft"]["common"]["duration"] == "three days"
    assert body["draft"]["common"]["ward"] is None
    assert body["draft"]["details"]["sewage_entering_homes"] is False


def test_persistence_and_optimistic_write_protection(client):
    session, headers = start(client)
    store = client.app.state.store
    token = headers["Authorization"][7:]
    copy_a = store.get(session["id"], token)
    copy_b = store.get(session["id"], token)
    copy_a.revision += 1
    copy_b.revision += 1
    store.save(copy_a, 0)
    with pytest.raises(HTTPException) as error:
        store.save(copy_b, 0)
    assert error.value.status_code == 409
    restarted = TestClient(create_app(Settings(database_path=store.path)))
    assert restarted.get(f"/v1/sessions/{session['id']}", headers=headers).json()["revision"] == 1


def test_concurrent_submit_only_creates_one_record(client):
    session, headers = prepare(client)
    token = headers["Authorization"][7:]
    store = client.app.state.store
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: store.submit(session["id"], token, 1), range(2)))
    assert results[0]["tracking_id"] == results[1]["tracking_id"]
    with store.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM grievances").fetchone()[0] == 1


def test_gemini_contract_and_no_secret_in_url(monkeypatch):
    captured = []

    def handler(request):
        captured.append(request)
        output = {"category": "water", "confidence": 0.9, "reason": "No water", "needs_clarification": False}
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP",
                              "content": {"parts": [{"text": json.dumps(output)}]}}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    provider = GeminiProvider(Settings(gemini_key="test-secret", gemini_model="test-model"))
    result = asyncio.run(provider.generate("route", {"text": "No water"}, Route))
    assert result.category == Category.water
    assert "test-secret" not in str(captured[0].url)
    assert captured[0].headers["x-goog-api-key"] == "test-secret"
    payload = json.loads(captured[0].content)
    assert payload["generationConfig"]["responseJsonSchema"] == Route.model_json_schema()


@pytest.mark.parametrize("reply", [{"candidates": []},
    {"candidates": [None]},
    {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "{}"}]}}]},
    {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "not JSON"}]}}]},
])
def test_gemini_rejects_blocked_incomplete_or_invalid_json(monkeypatch, reply):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply)), **kwargs))
    provider = GeminiProvider(Settings(gemini_key="test-secret", gemini_model="test-model"))
    with pytest.raises(ProviderError):
        asyncio.run(provider.generate("route", {}, Route))


def test_provider_failure_leaves_saved_draft_unchanged(tmp_path):
    class FailingProvider:
        async def route(self, session, text):
            raise ProviderError("AI unavailable")

    client = TestClient(create_app(Settings(database_path=str(tmp_path / "test.db")), FailingProvider()))
    session, headers = start(client)
    url = f"/v1/sessions/{session['id']}"
    assert client.post(url + "/turns", headers=headers,
                       json={"expected_revision": 0, "text": "drain overflow"}).status_code == 502
    assert client.get(url, headers=headers).json()["revision"] == 0


def test_gemini_retry_is_bounded_and_error_redacted(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, text="secret-provider-diagnostics")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs))
    async def no_wait(delay):
        pass
    monkeypatch.setattr("app.agents.asyncio.sleep", no_wait)
    provider = GeminiProvider(Settings(gemini_key="test-secret", gemini_model="test-model"))
    with pytest.raises(ProviderError) as error:
        asyncio.run(provider.generate("route", {}, Route))
    assert len(calls) == 3
    assert "secret-provider-diagnostics" not in str(error.value)
    assert error.value.code == "ai_rate_limited"
    assert error.value.status_code == 429


def test_operator_endpoint_disabled_without_key(tmp_path):
    client = TestClient(create_app(Settings(database_path=str(tmp_path / "test.db"))))
    _, _, grievance = file_complaint(client)
    assert client.post(f"/v1/operator/grievances/{grievance['tracking_id']}/status",
                       json={"expected_version": 1, "status": "assigned", "note": "Demo"}).status_code == 403


def test_expired_owner_token_cannot_track(client):
    session, headers, grievance = file_complaint(client)
    store = client.app.state.store
    saved = store.get(session["id"], headers["Authorization"][7:])
    saved.expires_at = "2000-01-01T00:00:00+00:00"
    saved.revision += 1
    store.save(saved, saved.revision - 1)
    assert client.get(f"/v1/grievances/{grievance['tracking_id']}", headers=headers).status_code == 401


def test_template_change_clears_old_detail_fields(client):
    session, headers = prepare(client)
    response = client.post(f"/v1/sessions/{session['id']}/turns", headers=headers,
                           json={"expected_revision": 1, "text": "Correction: two streetlights are broken"})
    body = response.json()
    assert body["draft"]["category"] == "streetlight"
    assert "sewage_entering_homes" not in body["draft"]["details"]
    assert body["state"] == "collecting"


def test_low_confidence_route_cannot_remain_ready(tmp_path):
    class UncertainProvider:
        async def route(self, session, text):
            return Route(category="water", confidence=0.4, reason="Unclear", needs_clarification=False)

    client = TestClient(create_app(Settings(database_path=str(tmp_path / "test.db")), UncertainProvider()))
    session, headers = prepare(client)
    response = client.post(f"/v1/sessions/{session['id']}/turns", headers=headers,
                           json={"expected_revision": 1, "text": "Actually something else"})
    assert response.json()["state"] == "collecting"
    assert response.json()["draft"]["category"] is None


@pytest.mark.parametrize("upstream,code,status", [
    (400, "ai_request_rejected", 502),
    (401, "ai_authentication_failed", 502),
    (402, "ai_billing_required", 502),
    (403, "ai_authentication_failed", 502),
    (404, "ai_model_unavailable", 502),
    (429, "ai_rate_limited", 429),
    (503, "ai_unavailable", 503),
])
def test_api_reports_provider_cause_without_changing_draft(tmp_path, monkeypatch, upstream, code, status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(upstream, json={"error": {"message": "private-provider-data test-secret"}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs))
    async def no_wait(delay):
        pass
    monkeypatch.setattr("app.agents.asyncio.sleep", no_wait)
    client = TestClient(create_app(Settings(database_path=str(tmp_path / "test.db"), provider="gemini",
                                           gemini_key="test-secret", gemini_model="test-model")))
    session, headers = start(client)
    url = f"/v1/sessions/{session['id']}"
    response = client.post(url + "/turns", headers=headers,
                           json={"expected_revision": 0, "text": "A drain is overflowing"})
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    assert response.json()["detail"]["upstream_status"] == upstream
    assert response.json()["detail"]["draft_unchanged"] is True
    assert "test-secret" not in response.text
    assert "private-provider-data" not in response.text
    assert len(calls) == (3 if upstream in {429, 503} else 1)
    assert client.get(url, headers=headers).json()["revision"] == 0


def test_provider_recovers_after_two_temporary_failures(monkeypatch):
    calls = []
    delays = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{
            "text": json.dumps({"category": "drainage", "confidence": 0.9,
                                "reason": "Drain overflow", "needs_clarification": False})}]}}]})

    async def capture_delay(delay):
        delays.append(delay)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs))
    monkeypatch.setattr("app.agents.asyncio.sleep", capture_delay)
    result = asyncio.run(GeminiProvider(Settings(gemini_key="test-secret", gemini_model="test-model"))
                         .generate("route", {}, Route))
    assert result.category == Category.drainage
    assert len(calls) == 3
    assert delays == [1.0, 2.0]


def test_provider_honors_long_retry_after_without_hammering(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "60"})
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs))
    with pytest.raises(ProviderError) as error:
        asyncio.run(GeminiProvider(Settings(gemini_key="test-secret", gemini_model="test-model"))
                    .generate("route", {}, Route))
    assert len(calls) == 1
    assert error.value.code == "ai_rate_limited"


def test_swagger_documents_provider_errors(client):
    responses = client.get("/openapi.json").json()["paths"]["/v1/sessions/{session_id}/turns"]["post"]["responses"]
    assert {"429", "502", "503"} <= responses.keys()

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents import FallbackProvider, GeminiProvider, GroqProvider, MockProvider, ProviderError, make_provider
from app.config import Settings
from app.main import create_app
from app.models import Route

ROUTE = {'category': 'drainage', 'confidence': .9, 'reason': 'Drain overflow', 'needs_clarification': False}


def groq_reply(value):
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}]})


def transport(monkeypatch, handler):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs))
    async def no_wait(delay):
        pass
    monkeypatch.setattr('app.agents.asyncio.sleep', no_wait)


def settings(**overrides):
    return Settings(provider='gemini', gemini_key='gemini-test-key', gemini_model='test-model',
                    groq_key='groq-test-key', **overrides)


def test_groq_request_uses_same_schema_and_server_side_auth(monkeypatch):
    captured = []
    def handler(request):
        captured.append(request)
        return groq_reply(ROUTE)
    transport(monkeypatch, handler)
    result = asyncio.run(GroqProvider(settings()).generate('instruction', {'text': 'Drain overflow'}, Route))
    request = captured[0]
    assert result.category == 'drainage'
    assert str(request.url) == 'https://api.groq.com/openai/v1/chat/completions'
    assert request.headers['Authorization'] == 'Bearer groq-test-key'
    body = json.loads(request.content)
    assert body['response_format']['json_schema']['schema'] == Route.model_json_schema()
    assert body['response_format']['json_schema']['strict'] is True
    assert body['messages'][0]['content'] == 'instruction'
    assert 'groq-test-key' not in str(request.url)
    assert 'groq-test-key' not in request.content.decode()


@pytest.mark.parametrize('failure', [429, 503, 401, 404, 'network', 'invalid', 'incomplete'])
def test_gemini_failure_falls_back_to_groq(monkeypatch, failure):
    hosts = []
    def handler(request):
        hosts.append(request.url.host)
        if request.url.host == 'api.groq.com':
            return groq_reply(ROUTE)
        if failure == 'network':
            raise httpx.ConnectError('private diagnostic', request=request)
        if failure in {'invalid', 'incomplete'}:
            return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP' if failure == 'invalid' else 'MAX_TOKENS',
                                   'content': {'parts': [{'text': 'not JSON'}]}}]})
        return httpx.Response(failure)
    transport(monkeypatch, handler)
    result = asyncio.run(make_provider(settings()).generate('route', {}, Route))
    assert result.category == 'drainage'
    assert hosts == ['generativelanguage.googleapis.com', 'api.groq.com']


def test_successful_primary_does_not_contact_groq(monkeypatch):
    captured = []
    def handler(request):
        captured.append(request.url.host)
        return httpx.Response(200, json={'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(ROUTE)}]}}]})
    transport(monkeypatch, handler)
    asyncio.run(make_provider(settings()).generate('route', {}, Route))
    assert captured == ['generativelanguage.googleapis.com']


@pytest.mark.parametrize('reply', [
    {'promptFeedback': {'blockReason': 'SAFETY'}},
    {'candidates': [{'finishReason': 'SAFETY'}]},
])
def test_moderation_block_is_not_rerouted(monkeypatch, reply):
    hosts = []
    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(200, json=reply)
    transport(monkeypatch, handler)
    with pytest.raises(ProviderError) as error:
        asyncio.run(make_provider(settings()).generate('route', {}, Route))
    assert error.value.code == 'ai_content_blocked'
    assert hosts == ['generativelanguage.googleapis.com']


def test_failed_fallback_leaves_api_session_unchanged(tmp_path, monkeypatch):
    hosts = []
    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(503, text='private diagnostics groq-test-key gemini-test-key')
    transport(monkeypatch, handler)
    client = TestClient(create_app(settings(database_path=str(tmp_path / 'test.db'))))
    session = client.post('/v1/sessions', json={'language': 'en'}).json()
    headers = {'Authorization': 'Bearer ' + session['access_token']}
    url = '/v1/sessions/' + session['id']
    response = client.post(url + '/turns', headers=headers, json={'expected_revision': 0, 'text': 'Drain overflow'})
    assert response.status_code == 503
    assert response.json()['detail']['code'] == 'ai_all_providers_failed'
    assert response.json()['detail']['draft_unchanged'] is True
    assert 'private diagnostics' not in response.text
    assert 'test-key' not in response.text
    assert hosts == ['generativelanguage.googleapis.com', 'api.groq.com', 'api.groq.com']
    assert client.get(url, headers=headers).json()['revision'] == 0


def test_api_can_route_and_extract_using_fallback(tmp_path, monkeypatch):
    schemas = []
    def handler(request):
        if request.url.host == 'generativelanguage.googleapis.com':
            return httpx.Response(503)
        schema_name = json.loads(request.content)['response_format']['json_schema']['name']
        schemas.append(schema_name)
        if schema_name == 'Route':
            return groq_reply(ROUTE)
        return groq_reply({'common': {'description': 'Drain overflow', 'duration': 'two days'},
                              'details': {'issue_type': 'overflow'},
                              'evidence': [{'field': 'common.description', 'quote': 'Drain overflow'},
                                           {'field': 'common.duration', 'quote': 'two days'},
                                           {'field': 'details.issue_type', 'quote': 'overflow'}]})
    transport(monkeypatch, handler)
    client = TestClient(create_app(settings(database_path=str(tmp_path / 'test.db'))))
    session = client.post('/v1/sessions', json={'language': 'en'}).json()
    response = client.post('/v1/sessions/' + session['id'] + '/turns',
                           headers={'Authorization': 'Bearer ' + session['access_token']},
                           json={'expected_revision': 0, 'text': 'Drain overflow for two days'})
    assert response.status_code == 200
    assert response.json()['revision'] == 1
    assert response.json()['draft']['category'] == 'drainage'
    assert response.json()['draft']['common']['duration'] == 'two days'
    assert schemas == ['Route', 'DrainageExtraction']
    assert client.get('/health').json()['fallback_provider'] == 'groq'


@pytest.mark.parametrize('kind', ['invalid', 'incomplete'])
def test_groq_invalid_output_is_rejected(monkeypatch, kind):
    def handler(request):
        if kind == 'incomplete':
            return httpx.Response(200, json={'choices': [{'finish_reason': 'length', 'message': {'content': '{}'}}]})
        return groq_reply({'category': 'invented-department'})
    transport(monkeypatch, handler)
    with pytest.raises(ProviderError):
        asyncio.run(GroqProvider(settings()).generate('route', {}, Route))


def test_no_groq_key_preserves_primary_and_mock_behavior():
    assert isinstance(make_provider(Settings(provider='gemini')), GeminiProvider)
    assert isinstance(make_provider(Settings(groq_key='configured-but-mock-mode')), MockProvider)
    provider = make_provider(settings())
    assert isinstance(provider, FallbackProvider)
    assert provider.primary.max_attempts == 1


def test_groq_settings_loaded_without_exposing_key(monkeypatch):
    monkeypatch.setenv('AI_PROVIDER', 'gemini')
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    monkeypatch.setenv('GEMINI_MODEL', 'test-model')
    monkeypatch.setenv('GROQ_API_KEY', 'groq-test-key')
    monkeypatch.setenv('GROQ_MODEL', 'openai/gpt-oss-20b')
    loaded = Settings.from_env()
    assert loaded.groq_key == 'groq-test-key'
    assert loaded.groq_model == 'openai/gpt-oss-20b'
    monkeypatch.setenv('GROQ_MODEL', '../invalid')
    with pytest.raises(ValueError, match='GROQ_MODEL'):
        Settings.from_env()


def test_groq_subscription_failure_is_actionable_and_not_retried(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(402, json={'message': 'private billing diagnostics groq-test-key'})
    transport(monkeypatch, handler)
    with pytest.raises(ProviderError) as error:
        asyncio.run(GroqProvider(settings()).generate('route', {}, Route))
    assert error.value.code == 'ai_billing_required'
    assert error.value.upstream_status == 402
    assert error.value.retryable is False
    assert 'Groq API billing or subscription is required' in str(error.value)
    assert 'private billing diagnostics' not in str(error.value)
    assert 'groq-test-key' not in str(error.value)
    assert len(requests) == 1


def test_fallback_subscription_failure_keeps_saved_draft(tmp_path, monkeypatch):
    def handler(request):
        return httpx.Response(503 if request.url.host == 'generativelanguage.googleapis.com' else 402)
    transport(monkeypatch, handler)
    client = TestClient(create_app(settings(database_path=str(tmp_path / 'test.db'))))
    session = client.post('/v1/sessions', json={'language': 'en'}).json()
    headers = {'Authorization': 'Bearer ' + session['access_token']}
    url = '/v1/sessions/' + session['id']
    response = client.post(url + '/turns', headers=headers,
                           json={'expected_revision': 0, 'text': 'A drain has overflowed'})
    detail = response.json()['detail']
    assert detail['code'] == 'ai_all_providers_failed'
    assert detail['upstream_status'] == 402
    assert 'subscription' in detail['message']
    assert detail['draft_unchanged'] is True
    assert client.get(url, headers=headers).json()['revision'] == 0

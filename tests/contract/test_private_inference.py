"""Privacy policy on the public HTTP entry points, before parsing or dispatch."""

import tempfile
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from fake_ollama.config import Settings
from fake_ollama.privacy import PRIVACY_MODE_ENV
from fake_ollama.server import create_app


@pytest.fixture
def private_app(monkeypatch):
    monkeypatch.setenv(PRIVACY_MODE_ENV, '1')
    settings = Settings(
        llama_cpp_defaults={'auto_start': True, 'binary_path': 'llama-server'},
        llama_cpp_targets=[{'name': 'owned', 'model': 'sample', 'model_path': 'sample.gguf'},
                           {'name': 'custom', 'model': 'sample', 'base_url': 'http://127.0.0.1:21808',
                            'start_command': 'unused'}],
        ollama_targets=[{'name': 'ollama', 'models': [{'name': 'sample'}]}],
        generic_openai_targets=[{'name': 'adapter', 'models': [{'name': 'sample'}]}],
        ollama_interfaces=[], api_interfaces=[{'name': 'api', 'host': '127.0.0.1', 'port': 21435,
            'access_tokens': ['test'], 'exposed_models': [
                {'model': 'sample', 'target': name, 'alias': name}
                for name in ('owned', 'custom', 'ollama', 'adapter')]}],
        h3_context_ir_profiles=[{'name': 'plan', 'providers': [
            {'name': 'local', 'model': 'sample', 'target': 'owned', 'modalities': ['text', 'image']}]}],
        playground_enabled=True, playground_port=21431, dashboard_enabled=False, admin_enabled=False)
    app = create_app(settings)
    # Any accidental dispatch must fail locally, including during a streaming response.
    app.state.llama_cpp_clients = {'owned': AsyncMock(), 'custom': object()}
    app.state.ollama_clients = {'ollama': object()}
    app.state.generic_openai_clients = {'adapter': object()}
    with TestClient(app, base_url='http://127.0.0.1:21431',
                    headers={'x-api-key': 'test'}) as client:
        yield client


@pytest.mark.parametrize('endpoint', ['/v1/messages', '/v1/chat/completions'])
@pytest.mark.parametrize('stream', [False, True])
def test_private_chat_gates_all_local_adapters(private_app, endpoint, stream):
    for target in ('ollama', 'custom', 'adapter'):
        response = private_app.post('http://127.0.0.1:21435' + endpoint, json={'model': target, 'stream': stream,
            'messages': [{'role': 'user', 'content': 'sample'}], 'max_tokens': 4})
        assert response.status_code == 409, response.text


@pytest.mark.parametrize('stream', [False, True])
def test_private_media_is_validated_before_stream_headers(private_app, stream):
    for endpoint, part in [
        ('/v1/messages', {'type': 'image', 'source': {'type': 'url', 'url': 'https://media.invalid/image'}}),
        ('/v1/chat/completions', {'type': 'image_url', 'image_url': {'url': 'https://media.invalid/image'}}),
        ('/v1/chat/completions', {'type': 'input_audio', 'input_audio': {'data': 'https://media.invalid/audio'}}),
        ('/v1/chat/completions', {'type': 'video_url', 'video_url': {'url': 'https://media.invalid/video'}}),
    ]:
        response = private_app.post('http://127.0.0.1:21435' + endpoint, json={'model': 'owned', 'stream': stream,
            'messages': [{'role': 'user', 'content': [part]}], 'max_tokens': 4})
        assert response.status_code == 409, response.text


def test_private_catalog_and_supported_chat_use_effective_settings(private_app):
    entries = {m['id']: m for m in private_app.get('/playground/api/models').json()['models']}
    assert entries['owned']['privacy_supported'] is True
    assert entries['custom']['privacy_supported'] is False
    assert entries['h3-context-ir-fake@plan']['privacy_supported'] is True
    client = private_app.app.state.llama_cpp_clients['owned']
    client.chat.return_value = {'choices': []}
    content = [{'type': 'text', 'text': 'A URL in plain text: https://example.invalid'},
               {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ=='}}]
    response = private_app.post('/v1/chat/completions', json={'model': 'owned',
        'messages': [{'role': 'user', 'content': content}]})
    assert response.status_code == 200, response.text
    assert client.chat.await_args.args[0]['messages'][0]['content'] == content


def test_private_media_generation_rejects_before_form_parser(private_app, monkeypatch):
    monkeypatch.setattr(Request, 'form', lambda *a, **kw: pytest.fail('form was parsed'))
    for path in ('images/edits', 'images/generations', 'videos/generations', 'music/generations'):
        response = private_app.post('/v1/' + path, files={'image': ('sample.bin', b'sample')})
        assert response.status_code == 409, response.text
    assert private_app.post('/playground/api/external-models', content=b'').status_code == 409


def test_private_local_planner_keeps_large_upload_in_memory(private_app, monkeypatch):
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, 'rollover',
                        lambda *a: pytest.fail('multipart rolled to disk'))
    planner = private_app.app.state.llama_cpp_clients['owned']
    planner.chat.return_value = {'choices': [{'message': {'content': '{}'}}]}
    response = private_app.post('/v1/videos/context-ir',
        data={'model': 'h3-context-ir-fake@plan', 'prompt': 'scene'},
        files={'image': ('reference.png', b'x' * (1024 * 1024 + 1))})
    assert response.status_code == 200, response.text
    assert planner.chat.await_count

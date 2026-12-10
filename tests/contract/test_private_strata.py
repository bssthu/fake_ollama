"""Exercise the installed Strata target shape without loading weights or using real credentials."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from fake_ollama.admin import _generic_openai_client_matches
from fake_ollama.config import Settings
from fake_ollama.generic_openai_client import GenericOpenAIClient
from fake_ollama.privacy import PRIVACY_MODE_ENV, backend_privacy_reason
from fake_ollama.server import create_app
from fake_ollama import strata_private
from fake_ollama.strata_private_worker import configure_environment


def test_strata_launch_profiles_match_gateway_context_length():
    root = Path(__file__).resolve().parents[2]
    service = root / "services/qwen4_strata"
    gateway = json.loads((service / "config.windows.json").read_text("utf-8"))
    context = Settings(model_profiles=gateway["model_profiles"]).profile_for("qwen4-35b-a3b").context_length
    assert context == 524288
    for profile in (service / "strata-run.json", root / "fake_ollama/strata_private.json"):
        args = json.loads(profile.read_text("utf-8"))["args"]
        assert int(args[args.index("--max-ctx") + 1]) == context


@pytest.fixture
def deployment(tmp_path):
    example = Path(__file__).resolve().parents[2] / 'services/qwen4_strata/config.windows.json'
    config = json.loads(example.read_text('utf-8'))
    config['generic_openai_targets'][0]['cwd'] = str(tmp_path)
    for rel in ('runtime/python/python.exe', strata_private.ENGINE_DIR / 'strata-q4-lite.exe'):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / 'runtime/VERSION').write_text('0.1.78')
    return Settings(generic_openai_targets=config['generic_openai_targets'], model_profiles=config['model_profiles'],
                    ollama_interfaces=[], api_interfaces=[{'name': 'api', 'port': 21435,
                        'access_tokens': ['sample'], 'exposed_models': config['exposed_models']}],
                    admin_enabled=False, dashboard_enabled=False, playground_enabled=True, playground_port=21431)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Strata deployment')
@pytest.mark.parametrize('private', [True, False])
def test_strata_chat_launch_and_catalog(deployment, private, monkeypatch):
    monkeypatch.setenv(PRIVACY_MODE_ENV, '1' if private else '0')
    target = deployment.generic_openai_targets[0]
    assert backend_privacy_reason(target) is None
    app = create_app(deployment)
    model = 'qwen4-35b-a3b'
    with TestClient(app, base_url='http://127.0.0.1:21435', headers={'x-api-key': 'sample'}) as client:
        backend = app.state.generic_openai_clients[target.name]
        assert _generic_openai_client_matches(backend, settings=deployment, target=target)
        assert bool(backend._start_argv) is private
        assert backend._start_command == (None if private else target.start_command)
        if private:
            assert backend._start_argv == strata_private.launch_argv(target)
            assert backend._auth_token == backend._launch_env['FAKE_OLLAMA_STRATA_KEY'] != ''
        else:
            assert backend._launch_env is None

        async def stream(self, body, **kwargs):
            assert body['model'] == 'qwen4-35b-a3b-balanced'
            yield 'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}'
            yield 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}'
            yield 'data: [DONE]'

        monkeypatch.setattr(GenericOpenAIClient, 'stream_chat', stream)
        payload = {'model': model, 'stream': True, 'max_tokens': 16, 'messages': [
            {'role': 'system', 'content': 'sample'}, {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}]}
        for path, end in [('/v1/chat/completions', '[DONE]'), ('/v1/messages', 'message_stop')]:
            response = client.post(path, json=payload)
            assert response.status_code == 200 and 'hello' in response.text and end in response.text
        catalog = client.get('http://127.0.0.1:21431/playground/api/models').json()['models'][0]
        chat = next(op for op in catalog['operations'] if op['id'] == 'chat')
        assert chat['accepts_images'] is (not private)
        assert chat['tool_calling']
        if private:
            assert catalog['privacy_supported']
            payload['messages'] = [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ=='}}]}]
            assert client.post('/v1/chat/completions', json=payload).status_code == 409


def test_private_strata_does_not_trust_a_model_name(deployment):
    target = deployment.generic_openai_targets[0]
    for changes in ({'start_command': 'custom-launcher'}, {'stop_command': 'custom-stop'},
                    {'base_url': 'http://other.invalid:21494'}, {'auto_start': False}):
        assert backend_privacy_reason(target.model_copy(update=changes)) is not None
    (Path(target.cwd) / 'runtime/VERSION').write_text('unverified')
    assert backend_privacy_reason(target) is not None


def test_private_worker_environment_keeps_device_without_native_diagnostics():
    with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1', 'STRATA_DEBUG': '1',
                                 'FAKE_OLLAMA_STRATA_KEY': 'test', 'SSLKEYLOGFILE': 'unused'}):
        configure_environment('test')
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
        assert os.environ['STRATA_API_KEY'] == 'test'
        assert os.environ['CUDA_CACHE_DISABLE'] == '1'
        assert not {'STRATA_DEBUG', 'SSLKEYLOGFILE', 'FAKE_OLLAMA_STRATA_KEY'} & os.environ.keys()

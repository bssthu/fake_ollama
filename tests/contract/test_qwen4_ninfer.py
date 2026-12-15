import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fake_ollama import ninfer
from fake_ollama.admin import _generic_openai_client_matches
from fake_ollama.config import Settings
from fake_ollama.generic_openai_client import GenericOpenAIClient
from fake_ollama.privacy import PRIVACY_MODE_ENV, backend_privacy_reason
from fake_ollama.server import create_app

PROFILE = Path(__file__).resolve().parents[2] / "services/qwen4_ninfer/config.windows.json"


def test_ninfer_windows_profile():
    config = json.loads(PROFILE.read_text("utf-8"))
    exposed = config.pop("exposed_models")
    settings = Settings(**config, api_interfaces=[{
        "name": "api", "port": 21435, "access_tokens": ["sample"], "exposed_models": exposed,
    }])
    target, = settings.generic_openai_targets
    args = ninfer.arguments(2048)
    assert target.base_url == f"http://127.0.0.1:{ninfer.PORT}"
    assert target.models[0].wire_id == args[args.index("--model-id") + 1] == ninfer.MODEL
    assert target.stop_command == target.start_command + " --stop"
    assert exposed == [{"target": target.name, "model": ninfer.MODEL, "alias": ninfer.MODEL}]
    assert int(args[args.index("--max-context") + 1]) == settings.profile_for(ninfer.MODEL).context_length == 131072
    assert args[args.index("--spec") + 1] == "dflash2"
    assert args[args.index("--expert-residency") + 1] == "host"


def test_expert_cache_shrinks_when_desktop_needs_more_vram():
    cache = ninfer.expert_cache_mib
    assert 0 < cache(6144) < cache(2048) <= cache(0)
    with pytest.raises(RuntimeError, match="VRAM"):
        cache(20 * 1024)


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    config = json.loads(PROFILE.read_text("utf-8"))
    target = config["generic_openai_targets"][0]
    target["cwd"] = str(tmp_path)
    project = PROFILE.parents[2].as_posix()
    for key in ("start_command", "stop_command"):
        target[key] = target[key].replace("I:/Projects/fake_ollama", project)
    for name in (ninfer.ENGINE, ninfer.WEIGHTS, ninfer.TABLE):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    data = (hashlib.sha256(b"").hexdigest() + "  ninfer-serve.exe\n").encode()
    (tmp_path / ninfer.ENGINE.parent / "SHA256SUMS.txt").write_bytes(data)
    monkeypatch.setattr(ninfer, "MANIFEST_SHA256", hashlib.sha256(data).hexdigest())
    api = {"name": "api", "port": 21435, "access_tokens": ["sample"],
           "exposed_models": config.pop("exposed_models")}
    return Settings(**config, api_interfaces=[api], ollama_interfaces=[], admin_enabled=False,
                    dashboard_enabled=False, playground_enabled=True, playground_port=21431)


def test_runtime_integrity_and_private_environment(deployment, monkeypatch):
    root = Path(deployment.generic_openai_targets[0].cwd)
    ninfer.verify_runtime(root)
    (root / ninfer.ENGINE).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ninfer.verify_runtime(root)
    monkeypatch.setenv("SystemRoot", "Windows")
    monkeypatch.setenv("PROGRAMFILES", "Programs")
    for key in ("NINFER_DEBUG", "SSLKEYLOGFILE", "HF_TOKEN", ninfer.KEY_ENV, ninfer.ADMIN_ENV):
        monkeypatch.setenv(key, "private")
    env = ninfer.private_environment()
    assert env["PROGRAMFILES"] == "Programs" and env["CUDA_CACHE_DISABLE"] == "1"
    assert "private" not in env.values()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows RTX 4090 deployment")
def test_private_ninfer_rejects_custom_launch(deployment):
    target = deployment.generic_openai_targets[0]
    assert backend_privacy_reason(target) is None
    for change in ({"start_command": "custom"}, {"stop_command": "custom"},
                   {"base_url": "http://other.invalid:21495"}, {"auto_start": False},
                   {"manage_external_runtime": True}, {"health_path": "/custom"}):
        assert backend_privacy_reason(target.model_copy(update=change))
    (Path(target.cwd) / ninfer.ENGINE.parent / "SHA256SUMS.txt").write_bytes(b"untrusted")
    assert backend_privacy_reason(target)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows RTX 4090 deployment")
@pytest.mark.parametrize("private", [True, False])
def test_ninfer_gateway(deployment, monkeypatch, private):
    monkeypatch.setenv(PRIVACY_MODE_ENV, "1" if private else "0")
    target = deployment.generic_openai_targets[0]
    app = create_app(deployment)
    with TestClient(app, base_url="http://127.0.0.1:21435", headers={"x-api-key": "sample"}) as client:
        backend = app.state.generic_openai_clients[target.name]
        assert _generic_openai_client_matches(backend, settings=deployment, target=target)
        if not private:
            assert backend._start_command == target.start_command
            assert backend._stop_command == target.stop_command
            assert backend._launch_env is None
            return
        assert backend._start_argv == ninfer.PRIVATE_ARGV
        assert backend._start_command is backend._stop_command is backend._stderr_log_path() is None
        assert backend._auth_token == backend._launch_env[ninfer.KEY_ENV] != ""
        assert backend._launch_env[ninfer.ADMIN_ENV] != backend._auth_token
        catalog = client.get("http://127.0.0.1:21431/playground/api/models").json()["models"][0]
        assert catalog["privacy_supported"]
        assert next(op for op in catalog["operations"] if op["id"] == "chat")["accepts_images"]

        calls = []

        async def stream(self, body, **kwargs):
            calls.append(body)
            yield 'data: {"choices":[{"index":0,"delta":{"content":"blue"},"finish_reason":null}]}'
            yield 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        monkeypatch.setattr(GenericOpenAIClient, "stream_chat", stream)
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        body = {"model": ninfer.MODEL, "stream": True, "max_tokens": 32,
                "messages": [{"role": "user", "content": [part]}]}
        assert "[DONE]" in client.post("/v1/chat/completions", json=body).text
        for url in ("https://example.invalid/a.png", "file:///a.png", "relative.png", "data:image/png;base64,YQ=="):
            part["image_url"]["url"] = url
            assert client.post("/v1/chat/completions", json=body).status_code == 409
        part.clear()
        part.update(type="image", source={"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="})
        assert "message_stop" in client.post("/v1/messages", json=body).text
        part["source"] = {"type": "url", "url": "https://example.invalid/a.png"}
        assert client.post("/v1/messages", json=body).status_code == 409
        assert len(calls) == 2

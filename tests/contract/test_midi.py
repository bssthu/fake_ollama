import json

import httpx
from fastapi.testclient import TestClient

from fake_ollama.config import Settings
from fake_ollama.generic_openai_client import GenericOpenAIClient
from fake_ollama.server import create_app


def test_midi_listener_discovery_validation_and_dispatch():
    exposure = {"model": "composer", "target": "local", "alias": "music"}
    settings = Settings(
        api_interfaces=[{"name": "api", "port": 21435, "exposed_models": [exposure], "access_tokens": ["key"]}],
        ollama_interfaces=[{"name": "ollama", "port": 21434, "exposed_models": [exposure]}],
        model_profiles=[{"model": "composer", "target": "local", "capabilities": ["midi_generation"]}],
        generic_openai_targets=[{"name": "local", "models": [{"name": "composer", "upstream_id": "native"}]}],
        playground_enabled=True, playground_port=21431,
    )
    sent = []
    def upstream(request):
        if request.method == "POST":
            sent.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "native", "seed": 123})

    app = create_app(settings)
    app.state.generic_openai_clients = {"local": GenericOpenAIClient(
        base_url="http://native", client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )}
    path = "/v1/midi/generations"
    payload = {"model": "music", "key": "Dm", "seed": 123}
    with TestClient(app, base_url="http://127.0.0.1:21435") as client:
        assert client.post(path, json=payload).status_code == 401
        client.headers["Authorization"] = "Bearer key"
        assert client.post("http://127.0.0.1:21434" + path, json=payload).status_code == 404
        assert client.post(path, json={**payload, "model": "hidden"}).status_code == 404
        for extra in ({"events": -1}, {"instruments": [128]}, {"prompt": "music"}, {"midi_base64": "invalid"}):
            assert client.post(path, json={**payload, **extra}).status_code == 400
        assert client.post("/v1/chat/completions", json={"model": "music", "messages": []}).status_code == 400
        entries = client.get("http://127.0.0.1:21431/playground/api/models").json()["models"]
        assert [op["id"] for op in entries[0]["operations"]] == ["midi_generation"]
        assert client.post(path, json=payload).json() == {"model": "music", "seed": 123}
        assert client.post("http://127.0.0.1:21431" + path, json=payload).status_code == 200
        assert len(sent) == 2 and sent[0]["model"] == "native" and sent[0]["key"] == "Dm"

"""Exercise music discovery, reference uploads and workflow binding through both listeners."""
import base64
import io
import json
import wave

import httpx
from fastapi.testclient import TestClient

from fake_ollama.comfyui_client import ComfyUIClient
from fake_ollama.config import Settings
from fake_ollama.server import create_app


def test_music_workflows_and_listeners():
    presets = {"ace": "ace_step_1_5", "mm": "minimax_music_3"}
    exposures = [dict(model=k, alias=k+"-public", target=k) for k in presets]
    settings = Settings(
        comfyui_targets=[dict(name=k, model=k, preset=p) for k, p in presets.items()],
        model_profiles=[dict(model=k, target=k, capabilities=["music_generation"]) for k in presets],
        api_interfaces=[dict(name="api", port=21435, access_tokens=["key"], exposed_models=exposures)],
        ollama_interfaces=[dict(name="ollama", port=21434, exposed_models=exposures)],
        playground_enabled=True, playground_port=21431,
    )
    prompts = []
    header = b"fLaC\x80\x00\x00\x22" + bytes(10) + ((48000 << 44) + 96000).to_bytes(8, "big") + bytes(16)

    def transport(req):
        path = req.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={})
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "input.wav"})
        if path == "/prompt":
            prompts.append(json.loads(req.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "test"})
        if path == "/history/test":
            return httpx.Response(200, json={"test": {"status": {"completed": True}, "outputs": {
                "8": {"audio": [{"filename": "out.flac"}]}}}})
        assert path == "/view"
        return httpx.Response(200, content=header)

    app = create_app(settings)
    app.state.comfyui_clients = {t.name: ComfyUIClient("http://comfy", workflow_config=t.workflow_config(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(transport))) for t in settings.comfyui_targets}
    path = "/v1/music/generations"
    body = dict(model="ace-public", prompt="quiet piano", seed=8, duration=2)
    with TestClient(app, base_url="http://testserver:21435") as client:
        assert client.post(path, json=body).status_code == 401
        client.headers["x-api-key"] = "key"
        assert client.post("http://testserver:21434"+path, json=body).status_code == 404
        assert client.post("/v1/chat/completions", json=body).status_code == 400
        discovery = client.get("http://testserver:21431/playground/api/models").json()["models"]
        ops = {m["id"]: m["operations"][0] for m in discovery}
        assert ops["ace-public"]["accepts_reference_audio"] and ops["mm-public"]["duration_is_maximum"]
        for extra in ({"model":"hidden"}, {"duration":181}, {"model":"mm-public","bpm":120}):
            assert client.post(path, json={**body, **extra}).status_code in (400, 404)
        for model in presets:
            result = client.post(path, json={**body, "model":model+"-public"}).json()
            assert result["seed"] == 8 and result["duration_seconds"] == 2
            assert base64.b64decode(result["data"][0]["b64_json"]) == header
        assert prompts[0]["2"]["inputs"]["tags"] == "quiet piano"
        assert prompts[0]["2"]["inputs"]["generate_audio_codes"]
        assert prompts[1]["4"]["inputs"]["max_duration"] == 2
        raw = io.BytesIO()
        with wave.open(raw, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "uncompressed"))
            wav.writeframes(bytes(16000))
        def cover(model, data):
            return client.post("http://testserver:21431"+path, data={**body, "model":model},
                               files={"reference_audio": ("file.wav", data, "audio/wav")})
        assert cover("mm-public", raw.getvalue()).status_code == 400
        assert cover("ace-public", b"bad").status_code == 400
        assert cover("ace-public", raw.getvalue()).status_code == 200
        assert len(prompts) == 3 and prompts[-1]["10"]["inputs"]["audio"] == "input.wav"
        assert not prompts[-1]["2"]["inputs"]["generate_audio_codes"]

"""Run the Windows RTX 4090 build from the local model directory."""

import argparse
import json
from pathlib import Path
import secrets
import sys
import tempfile

import httpx
import psutil


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fake_ollama.ninfer import ENGINE, MODEL, PROFILES, arguments, expert_cache_mib, used_vram_mib


def running_server(state_path: Path):
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        proc = psutil.Process(state["pid"])
        if proc.create_time() == state["created"] and Path(proc.exe()) == ENGINE.resolve():
            return proc, state["key"]
    except (FileNotFoundError, psutil.NoSuchProcess):
        pass
    return None


def serve(model: str, state_path: Path) -> int:
    used = used_vram_mib()
    args = arguments(used, model)
    print(f"NInfer baseline {used} MiB, expert cache {expert_cache_mib(used, model)} MiB", file=sys.stderr)
    if running_server(state_path):
        raise RuntimeError("NInfer is already running")
    state_path.unlink(missing_ok=True)
    key = secrets.token_urlsafe(32)
    stream = state_path.open("x", encoding="utf-8")
    try:
        with stream, psutil.Popen([*args, "--admin-token", key]) as proc:
            json.dump({"pid": proc.pid, "created": proc.create_time(), "key": key}, stream)
            stream.flush()
            return proc.wait()
    finally:
        state_path.unlink(missing_ok=True)


def stop(port: int, state_path: Path) -> None:
    server = running_server(state_path)
    if not server:
        return
    proc, key = server
    with httpx.Client(trust_env=False, timeout=15) as client:
        client.post(f"http://127.0.0.1:{port}/shutdown",
                    headers={"Authorization": "Bearer " + key}).raise_for_status()
    proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=PROFILES, default=MODEL)
    parser.add_argument("--stop", action="store_true")
    options = parser.parse_args()
    port = PROFILES[options.model].port
    state_path = Path(tempfile.gettempdir()) / f"fake-ollama-ninfer-{port}.json"
    if options.stop:
        stop(port, state_path)
    else:
        raise SystemExit(serve(options.model, state_path))

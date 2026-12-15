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
from fake_ollama.ninfer import ENGINE, PORT, arguments, expert_cache_mib, used_vram_mib

STATE = Path(tempfile.gettempdir()) / f"fake-ollama-ninfer-{PORT}.json"


def running_server():
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        proc = psutil.Process(state["pid"])
        if proc.create_time() == state["created"] and Path(proc.exe()) == ENGINE.resolve():
            return proc, state["key"]
    except (FileNotFoundError, psutil.NoSuchProcess):
        pass
    return None


def serve() -> int:
    used = used_vram_mib()
    args = arguments(used)
    print(f"NInfer baseline {used} MiB, expert cache {expert_cache_mib(used)} MiB", file=sys.stderr)
    if running_server():
        raise RuntimeError("NInfer is already running")
    STATE.unlink(missing_ok=True)
    key = secrets.token_urlsafe(32)
    stream = STATE.open("x", encoding="utf-8")
    try:
        with stream, psutil.Popen([*args, "--admin-token", key]) as proc:
            json.dump({"pid": proc.pid, "created": proc.create_time(), "key": key}, stream)
            stream.flush()
            return proc.wait()
    finally:
        STATE.unlink(missing_ok=True)


def stop() -> None:
    server = running_server()
    if not server:
        return
    proc, key = server
    with httpx.Client(trust_env=False, timeout=15) as client:
        client.post(f"http://127.0.0.1:{PORT}/shutdown",
                    headers={"Authorization": "Bearer " + key}).raise_for_status()
    proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true")
    if parser.parse_args().stop:
        stop()
    else:
        raise SystemExit(serve())

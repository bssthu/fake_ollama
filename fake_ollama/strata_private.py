"""Private launch for the shipped Windows Qwen4 Strata deployment."""

import os
from pathlib import Path
from urllib.parse import urlsplit


MODEL = "qwen4-35b-a3b-balanced"
STANDARD_COMMAND = (r'set "STRATA_COMPONENTS_DIR=%CD%\runtime\components" && '
                    r'set "STRATA_DATA_DIR=%CD%\state" && runtime\bin\strata.cmd serve --config strata-run.json --offline')
ENGINE_DIR = Path("runtime/components/shapes/q4_lite/engine/0.1.77-cuda13")


def launch_argv(target) -> list[str] | None:
    """Recognise the existing deployment, but never execute its shell command in private mode."""
    if (os.name != "nt" or not target.auto_start or not target.cwd
            or target.manage_external_runtime or target.stop_command
            or (target.start_command or "").strip() != STANDARD_COMMAND
            or target.health_path != "/health" or len(target.models) != 1
            or target.models[0].wire_id != MODEL):
        return None
    root = Path(target.cwd)
    if not root.is_absolute() or root.drive.startswith("\\\\"):
        return None
    python = root / "runtime/python/python.exe"
    try:
        url = urlsplit(target.base_url)
        port = url.port
        if (not port or target.base_url.rstrip("/") != f"http://127.0.0.1:{port}"
                or (root / "runtime/VERSION").read_text("utf-8").strip() != "0.1.78"
                or not python.is_file() or not (root / ENGINE_DIR / "strata-q4-lite.exe").is_file()):
            return None
    except (OSError, ValueError):
        return None
    return [str(python), "-I", "-B", str(Path(__file__).resolve().with_name("strata_private_worker.py")),
            str(port)]


def require_text_chat(payload):
    """The pinned Strata vision reader requires a temporary image file."""
    from fastapi import HTTPException
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise HTTPException(400, "messages must be an array")
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list) and any(
                not isinstance(part, dict) or part.get("type") != "text" for part in content):
            raise HTTPException(409, "Strata 隐私模式支持文本和工具对话；当前媒体输入需要临时文件")

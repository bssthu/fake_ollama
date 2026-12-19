"""Lifecycle-managed client for generic OpenAI-compatible model servers.

This covers vLLM, SGLang, TGI, and small adapter services that expose the
OpenAI Chat Completions surface but still need fake_ollama to own start/stop,
health checks, queueing, and resource coordination.
"""

from __future__ import annotations

import asyncio
import re
import secrets
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from . import ninfer
from .llama_cpp_client import LlamaCppClient
from .privacy import privacy_mode_enabled, private_generic_argv
from .strata_private import require_text_chat


class GenericOpenAIClient(LlamaCppClient):
    """A generic OpenAI-compatible lifecycle client.

    The request/streaming protocol is the same as llama.cpp's OpenAI server,
    so this intentionally reuses the battle-tested lifecycle implementation
    while giving the target a generic identity and log file namespace.
    """

    # Some adapters load weights on the first inference after /health succeeds.
    _health_confirms_model = False

    def __init__(self, *args, target_name: str = "generic_openai", private_argv=None, **kwargs) -> None:
        self.configured_auth_token = kwargs.get("auth_token", "")
        self._private_ninfer = private_argv in ninfer.PRIVATE_ARGV.values()
        if private_argv is not None:
            key = secrets.token_hex(32)
            self._admin_key = secrets.token_hex(32) if self._private_ninfer else None
            kwargs.update(start_argv=private_argv, start_command=None, stop_command=None,
                          auth_token=key, launch_env=self.private_environment(key))
        super().__init__(
            *args,
            target_name=target_name,
            target_prefix="generic_openai",
            target_log_label="generic OpenAI",
            **kwargs,
        )

    @staticmethod
    def private_argv(target):
        return private_generic_argv(target) if privacy_mode_enabled() else None

    def private_environment(self, key):
        if self._private_ninfer:
            return {ninfer.KEY_ENV: key, ninfer.ADMIN_ENV: self._admin_key}
        return {"FAKE_OLLAMA_STRATA_KEY": key}

    def require_private_chat(self, payload):
        if not self._private_ninfer:
            return require_text_chat(payload)
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise HTTPException(400, "messages must be an array")
        for msg in messages:
            parts = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(parts, list):
                continue
            for part in parts:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind in ("text", "refusal"):
                    continue
                if kind == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else image
                    if ninfer.inline_image(url):
                        continue
                raise HTTPException(409, "NInfer 隐私模式仅接受文本、工具对话和内嵌图片")

    async def _terminate_owned_tree(self, process, *, timeout):
        if self._private_ninfer and process is self._process and process.returncode is None:
            # Use the same ownership-checked transport as inference, with a separate admin key.
            try:
                response = await self._client.post(
                    self._base + "/shutdown", timeout=timeout,
                    headers={"Authorization": "Bearer " + self._auth_token,
                             "x-api-key": self._admin_key},
                )
                if response.is_success:
                    await asyncio.wait_for(process.wait(), timeout=timeout)
            except (httpx.HTTPError, asyncio.TimeoutError):
                # A failed startup may never have opened a listener.
                pass
        return await super()._terminate_owned_tree(process, timeout=timeout)

    def _stderr_log_path(self) -> Optional[Path]:
        if privacy_mode_enabled():
            return None
        parsed = urlparse(self._base)
        port = parsed.port
        host = (parsed.hostname or "").strip()
        safe_target = re.sub(r"[^A-Za-z0-9._-]+", "_", self.target_id).strip("_")
        if port:
            stem = f"generic-openai-{port}"
        elif safe_target:
            stem = f"generic-openai-{safe_target}"
        else:
            return None
        if host and host not in {"127.0.0.1", "localhost", "::1"}:
            safe_host = re.sub(r"[^A-Za-z0-9._-]+", "_", host)
            stem = f"{stem}-{safe_host}"
        return Path("logs") / f"{stem}.err.log"

    async def generate_midi(self, payload: dict, *, estimated_vram_gb, estimated_memory_gb) -> dict:
        return await self._post_json(
            "/v1/midi/generations", "midi_generation", payload, estimated_vram_gb, estimated_memory_gb,
        )

    async def generate_motion(self, payload: dict, *, estimated_vram_gb, estimated_memory_gb) -> dict:
        return await self._post_json(
            "/v1/motions/generations", "motion_generation", payload,
            estimated_vram_gb, estimated_memory_gb,
        )

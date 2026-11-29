import httpx
from fastapi import HTTPException, Request
from pydantic import ValidationError

from .config import GenericOpenAITarget
from .midi_schema import MAX_BODY, MidiRequest
from .proxy_errors import _log_upstream_error, _upstream_error
from .routing import _authorise_interface, _backend_client, _dispatch


async def handle_midi(request: Request):
    _authorise_interface(request)
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > MAX_BODY:
            raise HTTPException(413, "MIDI request exceeds 384 KiB")
        raw.extend(part)
    try:
        body = MidiRequest.model_validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(400, exc.errors(include_input=False)[0]["msg"]) from exc
    backend, display = _dispatch(request, request.app.state.settings, body.model)
    profile = request.app.state.settings.profile_for(f"{display}@{backend.name}")
    if not isinstance(backend.source, GenericOpenAITarget) or "midi_generation" not in profile.capabilities:
        raise HTTPException(400, "Select a MIDI generation model")
    payload = body.model_dump(exclude_none=True)
    payload["model"] = backend.source.resolve_model(display)
    try:
        result = await _backend_client(request.app, backend).generate_midi(
            payload, estimated_vram_gb=profile.estimated_vram_gb, estimated_memory_gb=profile.estimated_memory_gb,
        )
    except httpx.HTTPError as exc:
        _log_upstream_error(request, exc, {"model": body.model})
        return _upstream_error(exc)
    return {**result, "model": body.model}

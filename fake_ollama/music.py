"""Music generation on a managed ComfyUI target, with an optional ACE audio reference."""
import io
import wave
from json import JSONDecodeError
from typing import Literal

import httpx
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.datastructures import UploadFile

from .config import ComfyUITarget
from .comfyui_presets import music_preset
from .proxy_errors import _log_upstream_error, _upstream_error
from .request_validation import _resolve_image_seed
from .routing import _authorise_interface, _backend_client, _dispatch

MAX_AUDIO_BYTES = 48 * 1024 * 1024
MAX_SECONDS = 180


class MusicRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    model: str = Field(min_length=1, max_length=512)
    prompt: str = Field(min_length=1, max_length=8000)
    lyrics: str = Field(default="[Instrumental]", max_length=12000)
    duration: float = Field(default=30, ge=1, le=MAX_SECONDS)
    seed: int | None = Field(default=None, ge=0, le=2**53-1)
    bpm: int | None = Field(default=None, ge=10, le=300)
    timesignature: Literal["2", "3", "4", "6"] | None = None
    keyscale: str | None = Field(default=None, pattern=r"^(C|C#|Db|D|D#|Eb|E|F|F#|Gb|G|G#|Ab|A|A#|Bb|B) (major|minor)$")


def flac_duration(data: bytes) -> float:
    # The first FLAC block is STREAMINFO. The sample rate and total samples
    # occupy the high 20 and low 36 bits of its final packed 64-bit field.
    if len(data) < 42 or data[:4] != b"fLaC" or data[4] & 0x7f or data[5:8] != b"\x00\x00\x22":
        raise ValueError("Invalid FLAC stream")
    packed = int.from_bytes(data[18:26], "big")
    rate = packed >> 44
    if not rate or not (packed & (2**36-1)):
        raise ValueError("FLAC must declare its sample rate and length")
    return (packed & (2**36-1)) / rate


def reference_input(data: bytes) -> tuple[bytes, str]:
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio reference exceeds 48 MiB")
    try:
        if data.startswith(b"fLaC"):
            duration = flac_duration(data)
            name = "reference.flac"
        else:
            with wave.open(io.BytesIO(data), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
                if wav.getnframes() * wav.getnchannels() * wav.getsampwidth() > len(data):
                    raise ValueError("Incomplete WAV")
            name = "reference.wav"
    except (EOFError, ValueError, wave.Error, ZeroDivisionError) as exc:
        raise HTTPException(400, "Use a PCM WAV or FLAC reference with a known duration") from exc
    if not 0 < duration <= MAX_SECONDS + .001:
        raise HTTPException(400, "Audio reference must be at most 180 seconds")
    return data, name


async def handle_music(request: Request):
    _authorise_interface(request)
    content_type = request.headers.get("content-type", "").partition(";")[0].lower().strip()
    reference = None
    if content_type == "multipart/form-data":
        async with request.form(max_files=1, max_fields=12, max_part_size=64 * 1024) as form:
            if len(form.multi_items()) != len(form):
                raise HTTPException(400, "Duplicate music request field")
            fields = dict(form)
            upload = fields.pop("reference_audio", None)
            if upload is not None:
                if not isinstance(upload, UploadFile):
                    raise HTTPException(400, "reference_audio must be an uploaded file")
                reference = reference_input(await upload.read(MAX_AUDIO_BYTES + 1))
    elif content_type == "application/json":
        try:
            fields = await request.json()
        except (JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(400, "Invalid JSON") from exc
    else:
        raise HTTPException(415, "Use application/json or multipart/form-data")
    try:
        body = MusicRequest.model_validate(fields)
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        raise HTTPException(400, f"{'.'.join(map(str, error['loc']))}: {error['msg']}") from exc

    settings = request.app.state.settings
    backend, model = _dispatch(request, settings, body.model)
    target = backend.source
    profile = settings.profile_for(f"{model}@{backend.name}")
    preset = music_preset(target.preset) if isinstance(target, ComfyUITarget) else None
    if not preset or "music_generation" not in profile.capabilities:
        raise HTTPException(400, "Select a music generation model")
    if not preset.cover and (
        reference or any(v is not None for v in (body.bpm, body.keyscale, body.timesignature))
    ):
        raise HTTPException(400, "MiniMax Music 3 accepts text and lyrics. Describe tempo, meter and key in the prompt.")
    params = body.model_dump(exclude_none=True, exclude={"model", "prompt", "seed"})
    seed = _resolve_image_seed({"seed": body.seed}, target, request.app, count=1)
    try:
        item = await _backend_client(request.app, backend).generate_music(
            model=target.resolve_model(model), prompt=body.prompt, seed=seed,
            params=params, reference_audio=reference, profile=profile,
        )
        try:
            seconds = flac_duration(item.data)
        except ValueError as exc:
            raise httpx.ProtocolError("ComfyUI returned invalid FLAC audio") from exc
    except httpx.HTTPError as exc:
        _log_upstream_error(request, exc, {"model": body.model})
        return _upstream_error(exc)
    return {"model": body.model, "seed": seed, "duration_seconds": seconds,
            "data": [{"mime_type": "audio/flac", "b64_json": item.b64_json}]}

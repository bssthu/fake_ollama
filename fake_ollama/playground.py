"""Dependency-free, capability-aware model playground."""

from __future__ import annotations

from pathlib import Path

import json
import httpx
from typing import List
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, Response, JSONResponse
from . import routing, playground_support

from .config import Settings
from .security import is_loopback_host
from .privacy import privacy_status, privacy_mode_enabled, backend_privacy_reason, require_standard_mode


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_PLAYGROUND_HTML = (_STATIC_DIR / "playground.html").read_text(encoding="utf-8")
_PLAYGROUND_CSS = (_STATIC_DIR / "playground.css").read_text(encoding="utf-8")
_PLAYGROUND_JS = (_STATIC_DIR / "playground.js").read_text(encoding="utf-8")

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def register_playground_routes(app: FastAPI) -> None:
    """Register static playground assets on the dedicated listener."""
    settings: Settings = app.state.settings
    if not settings.playground_enabled:
        return
    from .ocr_playground import register_ocr_routes
    register_ocr_routes(app)
    from .speech_playground import register_speech_routes
    register_speech_routes(app)

    @app.get("/playground", include_in_schema=False)
    @app.get("/playground/", include_in_schema=False)
    async def playground_index() -> HTMLResponse:
        html = (_STATIC_DIR / "playground.html").read_text(encoding="utf-8")
        return HTMLResponse(
            html.replace('隐私模式：等待连接服务器',
                '隐私模式：开启 · 内容仅在内存中处理' if privacy_status()['enabled'] else '隐私模式：关闭')
                .replace('id="privacyStatus" data-enabled="false"',
                         'id="privacyStatus" data-enabled="' + str(privacy_mode_enabled()).lower() + '"'),
            headers={
                **_NO_STORE_HEADERS,
                "Content-Security-Policy": (
                    "default-src 'self'; style-src 'self'; script-src 'self'; "
                    "connect-src 'self'; img-src 'self' data: blob:; "
                    "media-src 'self' data: blob:; frame-ancestors 'none'; "
                    "base-uri 'none'; form-action 'none'"
                ),
            },
        )

    @app.get("/playground/playground.css", include_in_schema=False)
    async def playground_css() -> Response:
        return Response(
            (_STATIC_DIR / "playground.css").read_text(encoding="utf-8"),
            media_type="text/css; charset=utf-8",
            headers=_NO_STORE_HEADERS,
        )

    @app.get("/playground/playground.js", include_in_schema=False)
    async def playground_js() -> Response:
        return Response(
            (_STATIC_DIR / "playground.js").read_text(encoding="utf-8"),
            media_type="text/javascript; charset=utf-8",
            headers=_NO_STORE_HEADERS,
        )

    @app.get("/playground/api/models", include_in_schema=False)
    async def playground_models(request: Request) -> JSONResponse:
        settings, iface = routing._model_interface_for_request(request)
        models = [
            playground_support._playground_model_entry(
                settings, iface, name, getattr(request.app.state, "decision_clients", {})
            )
            for name in routing._public_model_ids(iface)
        ]
        if privacy_mode_enabled():
            for entry in models:
                exposure = iface.exposure_for_public_id(entry['id']) if iface else None
                backend = settings.backend_by_name(exposure.target) if exposure else None
                reason = backend_privacy_reason(backend.source if backend else None)
                entry['privacy_supported'] = reason is None
                if reason:
                    for operation in entry.get('operations', []):
                        operation.update(configured=False, unavailable_reason=reason)
        models.extend(
            playground_support._playground_context_ir_entry(settings, iface, profile)
            for profile in settings.h3_context_ir_profiles
            if profile.enabled and profile.playground_visible
        )
        from .ocr_playground import ocr_catalog, playground_entries
        ocr, ocr_error = None, None
        if settings.playground_ocr_config:
            try:
                ocr = ocr_catalog(settings)
                models.extend(playground_entries(ocr))
            except HTTPException as exc:
                ocr_error = exc.detail
        actual = getattr(request.app.state, 'actual_listener_settings', settings)
        local = (is_loopback_host(actual.playground_host)
                 and request.client and is_loopback_host(request.client.host)
                 and is_loopback_host(request.url.hostname or ''))
        return JSONResponse(
            {
                "schema_version": 1,
                "privacy": privacy_status(),
                "speech_configured": bool(settings.playground_speech_config),
                "models": models,
                "authentication": "token" if iface.auth_required else ("local_anonymous" if local else "trusted_proxy_anonymous"),
                "ocr": ocr,
                "ocr_error": ocr_error,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/playground/api/external-models", include_in_schema=False)
    async def playground_external_models(request: Request) -> JSONResponse:
        settings, _iface = routing._model_interface_for_request(request)
        require_standard_mode('隐私模式禁止探测外部模型')
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        requested_profile = str(payload.get("profile") or "").strip()
        profile = settings.h3_context_ir_profile_by_name(requested_profile)
        if profile is None or not profile.enabled:
            raise HTTPException(
                status_code=404,
                detail=f"H3 Context-IR profile {requested_profile!r} not found",
            )
        if not profile.allow_external_api:
            raise HTTPException(
                status_code=403,
                detail="this H3 Context-IR profile does not allow external APIs",
            )
        protocol = playground_support._external_planner_protocol(payload.get("protocol"))
        base_url = playground_support._authorise_external_planner_url(profile, payload.get("base_url"))
        token = playground_support._external_planner_token(request)
        try:
            async with playground_support._external_planner_http_client(request.app) as client:
                response = await client.get(
                    f"{base_url}/v1/models",
                    headers=playground_support._external_planner_headers(protocol, token),
                    timeout=min(30.0, settings.timeout_seconds),
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    "external model detection failed: upstream returned "
                    f"HTTP {exc.response.status_code}"
                ),
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"external model detection failed: {exc}",
            ) from exc
        if not isinstance(data, dict):
            raise HTTPException(
                status_code=502,
                detail="external model endpoint returned a non-object response",
            )
        raw_models = data.get("data") or data.get("models") or []
        names: List[str] = []
        seen: set[str] = set()
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("id") or item.get("name") or item.get("model") or "").strip()
            if name and name not in seen:
                names.append(name)
                seen.add(name)
            if len(names) >= 1000:
                break
        return JSONResponse(
            {
                "protocol": protocol,
                "base_url": base_url,
                "models": names,
            },
            headers={"Cache-Control": "no-store"},
        )

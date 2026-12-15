"""Async client for llama.cpp's OpenAI-compatible server.

Used by the reverse proxy to expose llama.cpp models on the same external
surface as Ollama targets. The client also owns optional lifecycle management:
health-check, auto-start, and idle stop for processes it starts itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from . import runtime_ownership
from .process_utils import run_stop_command, process_tree_running
from .config import outbound_cycle_headers
from .process_utils import (
    create_managed_subprocess_exec,
    create_managed_subprocess_shell,
    terminate_process_tree,
)
from .privacy import privacy_mode_enabled
from .private_transport import PrivateModelTransport, UnownedModelConnection
from .request_data_log import (
    body_from_bytes,
    body_from_json,
    body_from_text,
    headers_from_mapping,
    log_data_event,
    request_data_logging_enabled,
)
from .vram import (
    VRAM_IDLE_RECLAIM_SECONDS,
    MemoryCoordinator,
    MemoryReleaseCandidate,
    VramCoordinator,
    VramReleaseCandidate,
)

from .lifecycle import BackendShuttingDownError, finish_cleanup

logger = logging.getLogger("fake_ollama")


# Compiled once, used by ``fetch_recent_stderr_events`` to classify the
# llama-server stderr lines that carry useful state transitions.  We classify
# rather than logging every line so the dashboard event stream stays short.
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STDERR_EVENT_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    (
        "prompt_processing_done",
        re.compile(
            r"slot update_slots:\s*id\s+(?P<slot>\d+)\s*\|\s*task\s+(?P<task>\d+)\s*\|\s*prompt processing done,\s*n_tokens\s*=\s*(?P<n_tokens>\d+),\s*batch\.n_tokens\s*=\s*(?P<batch>\d+)"
        ),
    ),
    (
        "stop_processing",
        re.compile(
            r"slot\s+release:\s*id\s+(?P<slot>\d+)\s*\|\s*task\s+(?P<task>\d+)\s*\|\s*stop processing:\s*n_tokens\s*=\s*(?P<n_tokens>\d+)(?:,\s*truncated\s*=\s*(?P<truncated>\d+))?"
        ),
    ),
    (
        "new_prompt",
        re.compile(
            r"slot update_slots:\s*id\s+(?P<slot>\d+)\s*\|\s*task\s+(?P<task>\d+)\s*\|\s*new prompt,\s*n_ctx_slot\s*=\s*(?P<ctx>\d+),\s*n_keep\s*=\s*(?P<keep>\d+),\s*task\.n_tokens\s*=\s*(?P<n_tokens>\d+)"
        ),
    ),
    (
        "launch_slot",
        re.compile(
            r"slot launch_slot_:\s*id\s+(?P<slot>\d+)\s*\|\s*task\s+(?P<task>\d+)\s*\|\s*processing task"
        ),
    ),
    (
        "error",
        re.compile(
            r"(?i)\b(error|abort(?:ed)?|failed|out of memory|cuda\s+error|cublas\s+error"
            r"|timed out waiting for|process exited while starting)\b"
        ),
    ),
    ("startup", re.compile(r"^\[startup\] ")),
    ("ready", re.compile(r"^\[ready\] ")),
)


def _quantile_seconds(sorted_values: List[float], q: float) -> Optional[float]:
    if not sorted_values:
        return None
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    idx = max(0, min(len(sorted_values) - 1, int(math.ceil(q * len(sorted_values))) - 1))
    return sorted_values[idx]


@dataclass
class _LoadedModel:
    model: str
    estimated_vram_gb: float
    last_used_monotonic: float
    estimated_memory_gb: float = 0.0


class LlamaCppClient:
    # A single-model llama-server only reports healthy once its GGUF is loaded.
    _health_confirms_model = True

    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str = "",
        timeout: float = 300.0,
        trust_env: bool = False,
        auto_start: bool = False,
        start_command: Optional[str] = None,
        start_argv: Optional[list] = None,
        stop_command: Optional[str] = None,
        manage_external_runtime: bool = False,
        stop_timeout_seconds: float = 30.0,
        ownership_active: bool = True,
        idle_timeout_seconds: Optional[float] = None,
        startup_timeout_seconds: float = 120.0,
        health_path: str = "/health",
        cwd: Optional[str] = None,
        launch_env: Optional[Dict[str, str]] = None,
        target_name: str = "llama.cpp",
        target_prefix: str = "llama.cpp",
        target_log_label: str = "llama.cpp",
        vram_coordinator: Optional[VramCoordinator] = None,
        memory_coordinator: Optional[MemoryCoordinator] = None,
        client: Optional[httpx.AsyncClient] = None,
        max_concurrent_requests: Optional[int] = None,
        request_read_timeout_seconds: Optional[float] = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._auth_token = auth_token
        self._timeout = timeout
        self._trust_env = trust_env
        self._request_read_timeout_seconds = request_read_timeout_seconds
        self._max_concurrent_requests = max_concurrent_requests
        self._auto_start = auto_start
        # Prefer argv (exec) over a shell string when both are provided:
        # exec captures the actual server PID instead of a cmd.exe wrapper,
        # which is essential for reliable termination on Windows.
        self._start_argv = list(start_argv) if start_argv else None
        self._start_command = start_command
        self._stop_command = stop_command
        self._manage_external_runtime = manage_external_runtime
        self._stop_timeout = stop_timeout_seconds
        self._used_since_last_stop = False
        self._idle_timeout = idle_timeout_seconds
        self._startup_timeout = startup_timeout_seconds
        self._health_path = health_path if health_path.startswith("/") else "/" + health_path
        self._cwd = cwd
        self._launch_env = launch_env
        self._target_log_label = target_log_label
        self.target_id = f"{target_prefix}:{target_name}"
        self._previous_stderr = self._stderr_checkpoint()
        self._last_start_failure: Optional[Dict[str, Any]] = None
        self._vram_coordinator = vram_coordinator
        self._memory_coordinator = memory_coordinator
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            # Allow caller to override only the upstream *read* timeout, so a
            # request that is queued behind other in-flight requests on a
            # single-slot llama.cpp server does not get killed by httpx's
            # default 5-tuple timeout. A negative or zero value disables the
            # read timeout entirely (httpx None == no timeout).
            if request_read_timeout_seconds is None:
                httpx_timeout: httpx.Timeout = httpx.Timeout(timeout)
            else:
                read_t = (
                    None
                    if request_read_timeout_seconds <= 0
                    else float(request_read_timeout_seconds)
                )
                httpx_timeout = httpx.Timeout(timeout, read=read_t)
            private = privacy_mode_enabled()
            self._client = httpx.AsyncClient(timeout=httpx_timeout, trust_env=trust_env and not private,
                transport=PrivateModelTransport(lambda: self._process) if private else None)
            self._owns_client = True
        # Local concurrency gate: when the upstream llama.cpp server only has
        # a small number of decoding slots (typically ``--parallel N``), we
        # serialise extra requests in fake_ollama instead of letting them all
        # pile up on the upstream TCP socket where they would otherwise time
        # out. ``None`` keeps the original unbounded behaviour.
        if max_concurrent_requests is not None and max_concurrent_requests > 0:
            self._request_semaphore: Optional[asyncio.Semaphore] = asyncio.Semaphore(
                max_concurrent_requests
            )
        else:
            self._request_semaphore = None
        self._queued = 0
        # Rolling history of completed-queue wait times (wall_ts, wait_seconds).
        # Used by the dashboard to surface p50/p95 wait latency per target.
        self._wait_history: Deque[Tuple[float, float]] = deque(maxlen=200)
        # Currently waiting in the gate: pending_id -> t0 (monotonic). Lets
        # the dashboard report the longest still-waiting request.
        self._wait_pending: Dict[int, float] = {}
        self._wait_next_id = 1
        # Cached snapshot of llama-server GET /slots (data, error, ts_wall),
        # populated by ``fetch_upstream_slots``. Dashboard reads this without
        # blocking if a recent sample exists.
        self._slots_cache: Optional[Tuple[float, Optional[List[Dict[str, Any]]], Optional[str]]] = None
        self._process: Optional[asyncio.subprocess.Process] = None
        self._started_by_us = False
        self._start_lock = asyncio.Lock()
        # Process and stop ownership is shared across clients of this runtime.
        self._active = 0
        self._request_refs = 0
        self._last_used = time.monotonic()
        self._loaded_model: Optional[_LoadedModel] = None
        self._shutdown_requested = False
        # Set when ``begin_shutdown`` is called so every request currently
        # blocked in ``_concurrency_slot`` wakes up at once and bails out,
        # instead of draining the queue one-by-one as the active request
        # finishes (or the upstream is killed and each next slot owner has
        # to discover the connection error). Lazily created on first use so
        # we don't bind to a loop at __init__ time.
        self._shutdown_event: Optional[asyncio.Event] = None
        self._ownership = runtime_ownership.register(self, group=getattr(self, "vram_runtime_group", None), active=ownership_active)
        self._start_lock = self._ownership.lock
        if self._vram_coordinator is not None:
            self._vram_coordinator.register(self)
        if self._memory_coordinator is not None:
            self._memory_coordinator.register(self)

    @property
    def idle_timeout_seconds(self) -> Optional[float]:
        return self._idle_timeout

    @property
    def active_requests(self) -> int:
        return self._active

    @property
    def queued_requests(self) -> int:
        return self._queued

    @property
    def last_used_monotonic(self) -> float:
        return self._last_used

    def _get_shutdown_event(self) -> asyncio.Event:
        ev = self._shutdown_event
        if ev is None:
            ev = asyncio.Event()
            if self._shutdown_requested:
                ev.set()
            self._shutdown_event = ev
        return ev

    @asynccontextmanager
    async def _concurrency_slot(self):
        sem = self._request_semaphore
        if self._shutdown_requested:
            raise BackendShuttingDownError(self.target_id)
        if sem is None:
            yield
            return
        self._queued += 1
        queued = True
        t0 = time.monotonic()
        pending_id = self._wait_next_id
        self._wait_next_id += 1
        self._wait_pending[pending_id] = t0
        shutdown_event = self._get_shutdown_event()
        acquire_task = asyncio.create_task(sem.acquire())
        shutdown_task = asyncio.create_task(shutdown_event.wait())
        try:
            await asyncio.wait({acquire_task, shutdown_task}, return_when=asyncio.FIRST_COMPLETED)
            if shutdown_event.is_set():
                raise BackendShuttingDownError(self.target_id)
            await acquire_task
            self._queued -= 1
            queued = False
            self._wait_pending.pop(pending_id, None)
            self._wait_history.append((time.time(), time.monotonic() - t0))
            yield
        finally:
            # The acquire task owns the permit until this join. Cancellation
            # after acquisition cannot erase that ownership or release twice.
            async def cleanup():
                nonlocal queued
                for task in (acquire_task, shutdown_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(acquire_task, shutdown_task, return_exceptions=True)
                if not acquire_task.cancelled() and acquire_task.exception() is None and acquire_task.result():
                    sem.release()
                if queued:
                    self._queued -= 1
                    queued = False
                self._wait_pending.pop(pending_id, None)
            await finish_cleanup(cleanup())

    def has_vram_reservation(self, model: str) -> bool:
        return self._loaded_model is not None

    def has_memory_reservation(self, model: str) -> bool:
        return self._loaded_model is not None

    def _begin_request_lifecycle(self) -> None:
        runtime_ownership.begin_request(self)
        self._used_since_last_stop = True
        self._request_refs += 1

    def _end_request_lifecycle(self) -> None:
        self._request_refs -= 1
        self._last_used = time.monotonic()

    def vram_release_candidates(
        self, *, now: float, idle_seconds: float
    ) -> list[VramReleaseCandidate]:
        if self._active or self._request_refs or self._loaded_model is None:
            return []
        if now - self._loaded_model.last_used_monotonic < idle_seconds:
            return []
        if not (self._ownership.can_manage()):
            return []
        loaded = self._loaded_model
        return [
            VramReleaseCandidate(
                owner_id=self.target_id,
                model=loaded.model,
                estimated_vram_gb=loaded.estimated_vram_gb,
                last_used_monotonic=loaded.last_used_monotonic,
                release=self._release_server_for_vram,
            )
        ]

    def vram_force_release_candidates(
        self, *, now: float
    ) -> list[VramReleaseCandidate]:
        if self._loaded_model is None:
            return []
        if not (self._ownership.can_manage()):
            return []
        loaded = self._loaded_model
        return [
            VramReleaseCandidate(
                owner_id=self.target_id,
                model=loaded.model,
                estimated_vram_gb=loaded.estimated_vram_gb,
                last_used_monotonic=loaded.last_used_monotonic,
                release=lambda: self._release_server_for_vram(force=True),
            )
        ]

    def memory_release_candidates(
        self, *, now: float, idle_seconds: float
    ) -> list[MemoryReleaseCandidate]:
        if self._active or self._request_refs or self._loaded_model is None:
            return []
        if self._loaded_model.estimated_memory_gb <= 0:
            return []
        if now - self._loaded_model.last_used_monotonic < idle_seconds:
            return []
        if not (self._ownership.can_manage()):
            return []
        loaded = self._loaded_model
        return [
            MemoryReleaseCandidate(
                owner_id=self.target_id,
                model=loaded.model,
                estimated_memory_gb=loaded.estimated_memory_gb,
                last_used_monotonic=loaded.last_used_monotonic,
                release=self._release_server_for_vram,
            )
        ]

    def memory_force_release_candidates(
        self, *, now: float
    ) -> list[MemoryReleaseCandidate]:
        if self._loaded_model is None or self._loaded_model.estimated_memory_gb <= 0:
            return []
        if not (self._ownership.can_manage()):
            return []
        loaded = self._loaded_model
        return [
            MemoryReleaseCandidate(
                owner_id=self.target_id,
                model=loaded.model,
                estimated_memory_gb=loaded.estimated_memory_gb,
                last_used_monotonic=loaded.last_used_monotonic,
                release=lambda: self._release_server_for_vram(force=True),
            )
        ]

    def loaded_model_snapshots(
        self,
        *,
        now: Optional[float] = None,
        idle_reclaim_seconds: float = VRAM_IDLE_RECLAIM_SECONDS,
    ) -> list[dict[str, object]]:
        if self._loaded_model is None:
            return []
        now = time.monotonic() if now is None else now
        loaded = self._loaded_model
        # ``last_used_monotonic`` is only refreshed when a request *finishes*
        # (via ``_touch_vram_reservation``). For long-running streams or while
        # requests sit in the local queue the model is obviously not idle, so
        # we report 0 idle whenever there is any in-flight or queued work —
        # otherwise the dashboard misleadingly shows a busy model as idle.
        in_flight = bool(self._active or self._request_refs or self._queued)
        if in_flight:
            idle_seconds = 0.0
        else:
            idle_seconds = max(0.0, now - loaded.last_used_monotonic)
        can_stop = bool(self._ownership.can_manage())
        return [
            {
                "backend": "llama.cpp",
                "target_id": self.target_id,
                "model": loaded.model,
                "estimated_vram_gb": loaded.estimated_vram_gb,
                "estimated_vram_mib": loaded.estimated_vram_gb * 1024.0,
                "estimated_memory_gb": loaded.estimated_memory_gb,
                "estimated_memory_mib": loaded.estimated_memory_gb * 1024.0,
                "active_requests": self._active,
                "queued_requests": self._queued,
                "request_refs": self._request_refs,
                "idle_seconds": idle_seconds,
                "reclaimable": (
                    can_stop and not in_flight and idle_seconds >= idle_reclaim_seconds
                ),
            }
        ]

    def begin_shutdown(self) -> None:
        if self._shutdown_requested:
            return
        self._shutdown_requested = True
        queued_before = self._queued
        ev = self._shutdown_event
        if ev is not None:
            ev.set()
        if queued_before:
            logger.info(
                "[%s] shutdown requested; releasing %d queued request(s) at once",
                self.target_id,
                queued_before,
            )

    def _headers(self, *, stream: bool = False) -> Dict[str, str]:
        headers = {"content-type": "application/json"}
        if stream:
            headers["accept"] = "text/event-stream"
        if self._auth_token:
            headers["authorization"] = f"Bearer {self._auth_token}"
            headers["x-api-key"] = self._auth_token
        headers.update(outbound_cycle_headers())
        return headers

    async def _terminate_owned_tree(self, process, *, timeout):
        return await terminate_process_tree(process, timeout=timeout)

    async def aclose(self) -> None:
        await runtime_ownership.close_client(self, terminate=self._terminate_owned_tree, run_command=run_stop_command)

    async def _ensure_vram(
        self, model: Optional[str], estimated_vram_gb: Optional[float]
    ) -> None:
        if self._vram_coordinator is None or estimated_vram_gb is None:
            return
        await self._vram_coordinator.ensure_available(
            self,
            model=model or "",
            estimated_vram_gb=estimated_vram_gb,
        )

    async def _ensure_memory(
        self, model: Optional[str], estimated_memory_gb: Optional[float]
    ) -> None:
        if self._memory_coordinator is None or estimated_memory_gb is None:
            return
        await self._memory_coordinator.ensure_available(
            self,
            model=model or "",
            estimated_memory_gb=estimated_memory_gb,
        )

    def _mark_vram_reserved(
        self, model: Optional[str], estimated_vram_gb: Optional[float]
    ) -> None:
        if not model or estimated_vram_gb is None:
            return
        self._used_since_last_stop = True
        existing = self._loaded_model
        self._loaded_model = _LoadedModel(
            model=model,
            estimated_vram_gb=estimated_vram_gb,
            last_used_monotonic=time.monotonic(),
            estimated_memory_gb=(
                existing.estimated_memory_gb
                if existing is not None and existing.model == model
                else 0.0
            ),
        )
        if self._vram_coordinator is not None:
            self._vram_coordinator.confirm_loaded(self.target_id, model)

    def _mark_model_loaded(
        self, model: str, estimated_vram_gb: Optional[float], estimated_memory_gb: Optional[float],
    ) -> None:
        self._mark_vram_reserved(model, estimated_vram_gb)
        self._mark_memory_reserved(model, estimated_memory_gb)

    def _mark_memory_reserved(
        self, model: Optional[str], estimated_memory_gb: Optional[float]
    ) -> None:
        if not model or estimated_memory_gb is None:
            return
        loaded = self._loaded_model
        if loaded is None or loaded.model != model:
            loaded = _LoadedModel(
                model=model,
                estimated_vram_gb=0.0,
                last_used_monotonic=time.monotonic(),
            )
            self._loaded_model = loaded
        loaded.estimated_memory_gb = estimated_memory_gb
        if self._memory_coordinator is not None:
            self._memory_coordinator.confirm_loaded(self.target_id, model)

    def _touch_vram_reservation(self, model: Optional[str]) -> None:
        if not model or self._loaded_model is None:
            return
        if self._loaded_model.model == model:
            self._loaded_model.last_used_monotonic = time.monotonic()

    def _discard_vram_pending(self, model: Optional[str]) -> None:
        if not model or self._vram_coordinator is None:
            return
        self._vram_coordinator.discard_pending(self.target_id, model)

    def _discard_memory_pending(self, model: Optional[str]) -> None:
        if not model or self._memory_coordinator is None:
            return
        self._memory_coordinator.discard_pending(self.target_id, model)

    def _clear_all_vram_state(self) -> None:
        loaded = self._loaded_model
        self._loaded_model = None
        if loaded is not None:
            if self._vram_coordinator is not None:
                self._vram_coordinator.discard_pending(self.target_id, loaded.model)
            if self._memory_coordinator is not None:
                self._memory_coordinator.discard_pending(self.target_id, loaded.model)

    def _stderr_log_path(self) -> Optional[Path]:
        """Derive a per-target stderr log file for the spawned llama-server.

        Captures llama-server's own diagnostics (offload report, batch/slot
        counts, tok/s, CUDA errors) which the proxy's normal log cannot see.
        Returns ``None`` if we cannot derive a stable, filesystem-safe name
        from the target — the caller falls back to DEVNULL in that case.
        """
        if privacy_mode_enabled():
            return None
        parsed = urlparse(self._base)
        port = parsed.port
        host = (parsed.hostname or "").strip()
        safe_target = re.sub(r"[^A-Za-z0-9._-]+", "_", self.target_id).strip("_")
        if port:
            stem = f"llama-server-{port}"
        elif safe_target:
            stem = f"llama-server-{safe_target}"
        else:
            return None
        if host and host not in {"127.0.0.1", "localhost", "::1"}:
            stem = f"{stem}-{re.sub(r'[^A-Za-z0-9._-]+', '_', host)}"
        return Path("logs") / f"{stem}.err.log"

    def _stderr_checkpoint(self) -> Optional[os.stat_result]:
        path = self._stderr_log_path()
        try:
            return path.stat() if path else None
        except OSError:
            return None

    async def _healthy(self) -> bool:
        try:
            resp = await self._client.get(
                self._base + self._health_path,
                headers=self._headers(),
                timeout=min(5.0, self._timeout),
            )
            return 200 <= resp.status_code < 300
        except UnownedModelConnection:
            raise
        except httpx.HTTPError:
            return False

    async def _ensure_ready(
        self, model: str = "", estimated_vram_gb: Optional[float] = None,
        estimated_memory_gb: Optional[float] = None,
    ) -> bool:
        if privacy_mode_enabled() and not (self._auto_start and self._start_argv and not self._start_command):
            raise UnownedModelConnection('隐私模式需要可直接启动的本机模型进程')
        healthy = await self._healthy()
        if not healthy:
            self._clear_all_vram_state()
        # A dead server's old reservation cannot pay for its replacement.
        await self._ensure_vram(model, estimated_vram_gb)
        await self._ensure_memory(model, estimated_memory_gb)
        if healthy:
            self._last_start_failure = None
            self._check_private_process()
            return True
        if self._shutdown_requested:
            raise httpx.ConnectError(
                "llama.cpp target is unavailable and fake-ollama is shutting down; "
                "refusing auto-start"
            )
        if not (self._auto_start and (self._start_argv or self._start_command)):
            return False

        async with self._start_lock:
            if await self._healthy():
                self._last_start_failure = None
                self._check_private_process()
                return True
            if self._shutdown_requested:
                raise httpx.ConnectError(
                    "llama.cpp target is unavailable and fake-ollama is shutting down; "
                    "refusing auto-start"
                )
            try:
                return await self._start_and_wait()
            except (OSError, httpx.ConnectError) as exc:
                if not self._shutdown_requested:
                    self._last_start_failure = {"type": "error", "text": str(exc), "ts": time.time()}
                if isinstance(exc, OSError):
                    raise httpx.ConnectError(f"Could not launch {self.target_id}: {exc}") from exc
                raise

    def _check_private_process(self):
        if privacy_mode_enabled() and (not self._started_by_us or self._process is None
                                       or self._process.returncode is not None):
            raise UnownedModelConnection('隐私模式禁止复用不属于本服务的现有模型进程')

    async def _start_and_wait(self) -> bool:
        await runtime_ownership.discard_finished_process(self, inspect=process_tree_running, terminate=terminate_process_tree)
        if self._ownership.process is None and not self._started_by_us:
            self._previous_stderr = self._stderr_checkpoint()
            self._last_start_failure = None
            stderr_log = self._stderr_log_path()
            if stderr_log is not None:
                logger.info(
                    "[%s] capturing llama-server stderr to %s",
                    self.target_id,
                    stderr_log,
                )
            if self._start_argv:
                logger.info(
                    "starting llama.cpp target %s with configured argv",
                    self.target_id,
                )
                self._process = await create_managed_subprocess_exec(
                    self._start_argv,
                    cwd=self._cwd,
                    env=self._launch_env,
                    stderr=stderr_log,
                )
            else:
                logger.info("starting llama.cpp target %s with configured command", self.target_id)
                self._process = await create_managed_subprocess_shell(
                    self._start_command,
                    cwd=self._cwd,
                    env=self._launch_env,
                    stderr=stderr_log,
                )
            self._started_by_us = True
            self._ownership.capture(self)

        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if await self._healthy():
                self._check_private_process()
                self._last_start_failure = None
                logger.info("llama.cpp target ready at %s", self._base)
                return True
            # Surface early subprocess death instead of silently waiting
            # the full startup_timeout. Common causes: binary_path points
            # to a directory, missing GGUF, port already bound, etc.
            proc = self._process
            if proc is not None and proc.returncode is not None and proc.returncode != 0:
                rc = proc.returncode
                # Retain process-tree ownership even after launcher failure.
                raise httpx.ConnectError(
                    f"llama.cpp target process exited with code {rc} before "
                    f"becoming healthy. Check the start_command / binary_path / "
                    "model_path and the runtime stderr log."
                )
            if self._shutdown_requested:
                raise httpx.ConnectError(
                    "fake-ollama is shutting down; aborting llama.cpp startup wait"
                )
            await asyncio.sleep(1.0)
        raise httpx.ConnectError(
            f"llama.cpp target did not become healthy within {self._startup_timeout}s"
        )

    async def chat(
        self,
        payload: Dict[str, Any],
        *,
        estimated_vram_gb: Optional[float] = None,
        estimated_memory_gb: Optional[float] = None,
    ) -> Dict[str, Any]:
        body = dict(payload)
        body["stream"] = False
        return await self._post_json(
            "/v1/chat/completions", "chat", body, estimated_vram_gb, estimated_memory_gb,
        )

    async def _post_json(
        self, path: str, operation: str, body: Dict[str, Any],
        estimated_vram_gb: Optional[float], estimated_memory_gb: Optional[float],
    ) -> Dict[str, Any]:
        url = self._base + path
        model = str(body.get("model") or "")
        self._begin_request_lifecycle()
        marked = False
        try:
            healthy = await self._ensure_ready(model, estimated_vram_gb, estimated_memory_gb)
            if healthy:
                # A long non-streaming generation withholds response headers
                # until decoding finishes. Account for the ready target now.
                self._mark_model_loaded(model, estimated_vram_gb, estimated_memory_gb)
                marked = True
            async with self._concurrency_slot():
                self._active += 1
                try:
                    try:
                        headers = self._headers()
                        if request_data_logging_enabled():
                            log_data_event(
                                "backend_request",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation=operation,
                                method="POST",
                                url=url,
                                headers=headers_from_mapping(headers),
                                body=body_from_json(body),
                            )
                        resp = await self._client.post(
                            url,
                            json=body,
                            headers=headers,
                        )
                        if request_data_logging_enabled():
                            log_data_event(
                                "backend_response_start",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation=operation,
                                method="POST",
                                url=url,
                                status=resp.status_code,
                                headers=headers_from_mapping(dict(resp.headers)),
                            )
                            log_data_event(
                                "backend_response_body",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation=operation,
                                method="POST",
                                url=url,
                                body=body_from_bytes(resp.content),
                            )
                            log_data_event(
                                "backend_response_end",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation=operation,
                                method="POST",
                                url=url,
                                status=resp.status_code,
                                response_bytes=len(resp.content),
                            )
                        resp.raise_for_status()
                        if not marked:
                            self._mark_model_loaded(model, estimated_vram_gb, estimated_memory_gb)
                            marked = True
                        return resp.json()
                    except BaseException as exc:
                        log_data_event(
                            "backend_error",
                            backend="llama.cpp",
                            target_id=self.target_id,
                            operation=operation,
                            method="POST",
                            url=url,
                            error=f"{exc.__class__.__module__}.{exc.__class__.__name__}: {exc}",
                        )
                        raise
                finally:
                    self._active -= 1
        finally:
            if not marked:
                self._discard_vram_pending(model)
                self._discard_memory_pending(model)
            self._touch_vram_reservation(model)
            self._end_request_lifecycle()

    async def stream_chat(
        self,
        payload: Dict[str, Any],
        *,
        estimated_vram_gb: Optional[float] = None,
        estimated_memory_gb: Optional[float] = None,
    ) -> AsyncIterator[str]:
        body = dict(payload)
        body["stream"] = True
        model = str(body.get("model") or "")
        self._begin_request_lifecycle()
        marked = False
        try:
            healthy = await self._ensure_ready(model, estimated_vram_gb, estimated_memory_gb)
            if healthy and self._health_confirms_model:
                self._mark_model_loaded(model, estimated_vram_gb, estimated_memory_gb)
                marked = True
            async with self._concurrency_slot():
                self._active += 1
                try:
                    try:
                        url = f"{self._base}/v1/chat/completions"
                        headers = self._headers(stream=True)
                        if request_data_logging_enabled():
                            log_data_event(
                                "backend_request",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation="stream_chat",
                                method="POST",
                                url=url,
                                headers=headers_from_mapping(headers),
                                body=body_from_json(body),
                            )
                        response_started = False
                        response_bytes = 0
                        outcome = "complete"
                        error: Optional[str] = None
                        stream_done = False
                        async with self._client.stream(
                            "POST",
                            url,
                            json=body,
                            headers=headers,
                        ) as resp:
                            response_started = True
                            log_data_event(
                                "backend_response_start",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation="stream_chat",
                                method="POST",
                                url=url,
                                status=resp.status_code,
                                headers=headers_from_mapping(dict(resp.headers)),
                            )
                            if resp.status_code >= 400:
                                error_body = await resp.aread()
                                response_bytes += len(error_body)
                                log_data_event(
                                    "backend_response_body",
                                    backend="llama.cpp",
                                    target_id=self.target_id,
                                    operation="stream_chat",
                                    method="POST",
                                    url=url,
                                    body=body_from_bytes(error_body),
                                )
                                log_data_event(
                                    "backend_response_end",
                                    backend="llama.cpp",
                                    target_id=self.target_id,
                                    operation="stream_chat",
                                    method="POST",
                                    url=url,
                                    status=resp.status_code,
                                    outcome="exception",
                                    response_bytes=response_bytes,
                                    error=f"http status {resp.status_code}",
                                )
                                resp.raise_for_status()
                            if not marked:
                                self._mark_model_loaded(model, estimated_vram_gb, estimated_memory_gb)
                                marked = True
                            try:
                                async for raw_line in resp.aiter_lines():
                                    if raw_line:
                                        response_bytes += len(raw_line.encode("utf-8"))
                                        if raw_line.strip() == "data: [DONE]":
                                            stream_done = True
                                        log_data_event(
                                            "backend_response_body",
                                            backend="llama.cpp",
                                            target_id=self.target_id,
                                            operation="stream_chat",
                                            method="POST",
                                            url=url,
                                            body=body_from_text(raw_line),
                                        )
                                        yield raw_line
                            except BaseException as exc:
                                if exc.__class__.__name__ == "GeneratorExit":
                                    outcome = "complete" if stream_done else "closed"
                                    error = None if stream_done else "consumer closed stream"
                                else:
                                    outcome = (
                                        "cancelled"
                                        if exc.__class__.__name__ == "CancelledError"
                                        else "exception"
                                    )
                                    error = (
                                        f"{exc.__class__.__module__}."
                                        f"{exc.__class__.__name__}: {exc}"
                                    )
                                raise
                            finally:
                                if response_started:
                                    log_data_event(
                                        "backend_response_end",
                                        backend="llama.cpp",
                                        target_id=self.target_id,
                                        operation="stream_chat",
                                        method="POST",
                                        url=url,
                                        status=resp.status_code,
                                        outcome=outcome,
                                        response_bytes=response_bytes,
                                        error=error,
                                    )
                    except BaseException as exc:
                        if exc.__class__.__name__ != "GeneratorExit":
                            log_data_event(
                                "backend_error",
                                backend="llama.cpp",
                                target_id=self.target_id,
                                operation="stream_chat",
                                method="POST",
                                url=f"{self._base}/v1/chat/completions",
                                error=f"{exc.__class__.__module__}.{exc.__class__.__name__}: {exc}",
                            )
                        raise
                finally:
                    self._active -= 1
        finally:
            if not marked:
                self._discard_vram_pending(model)
                self._discard_memory_pending(model)
            self._touch_vram_reservation(model)
            self._end_request_lifecycle()

    async def stop_if_idle(self) -> None:
        if not self._idle_timeout or self._ownership.busy():
            return
        # A successful stop_command clears _loaded_model and sets
        # _started_by_us=False. Do not keep re-running stop_command forever
        # just because it is configured on the target.
        if self._loaded_model is None and not self._started_by_us:
            return
        last_used = (
            self._loaded_model.last_used_monotonic
            if self._loaded_model is not None
            else self._last_used
        )
        idle_for = time.monotonic() - max(last_used, *(m._last_used for m in self._ownership.members))
        if idle_for < self._idle_timeout:
            return
        if not (self._ownership.can_manage()):
            return
        logger.info(
            "stopping idle %s target %s after %.1fs idle",
            self._target_log_label,
            self.target_id,
            idle_for,
        )
        await self.stop_if_owned()

    async def release_for_vram(self) -> bool:
        return await self._release_server_for_vram()

    async def _release_server_for_vram(self, *, force: bool = False) -> bool:
        if not force and (self._active or self._request_refs):
            return False
        if not (self._ownership.can_manage()):
            return False
        return await self.stop_if_owned()

    async def stop_if_owned(self) -> bool:
        return await runtime_ownership.stop_owned(self, terminate=self._terminate_owned_tree, run_command=run_stop_command)

    # ------------------------------------------------------------------
    # Dashboard telemetry
    # ------------------------------------------------------------------

    def queue_wait_metrics(
        self,
        *,
        now_monotonic: Optional[float] = None,
        now_wall: Optional[float] = None,
        history_window_seconds: float = 300.0,
    ) -> Dict[str, Any]:
        """Snapshot of queue depth and recent wait-time percentiles.

        The dashboard pairs this with the access log to distinguish "upstream
        is slow" (active high, queue empty) from "we are admission-gated"
        (queue grows, p95 wait climbs into the read-timeout window).
        """
        now_m = time.monotonic() if now_monotonic is None else now_monotonic
        now_w = time.time() if now_wall is None else now_wall
        cutoff = now_w - max(1.0, float(history_window_seconds))
        recent = sorted(s for ts, s in self._wait_history if ts >= cutoff)
        if self._wait_pending:
            pending_max: Optional[float] = max(
                now_m - t0 for t0 in self._wait_pending.values()
            )
        else:
            pending_max = None
        return {
            "target_id": self.target_id,
            "active": self._active,
            "queued": self._queued,
            "capacity": self._max_concurrent_requests or 0,
            "history_window_seconds": float(history_window_seconds),
            "history_size": len(recent),
            "p50_seconds": _quantile_seconds(recent, 0.5),
            "p95_seconds": _quantile_seconds(recent, 0.95),
            "max_seconds": recent[-1] if recent else None,
            "pending_max_seconds": pending_max,
        }

    async def fetch_upstream_slots(
        self, *, timeout: float = 2.0
    ) -> Dict[str, Any]:
        """Pull llama-server's GET /slots and cache the result.

        Returns ``{"slots": [...], "error": None}`` on success. The endpoint
        is opt-in on recent llama-server builds (``--slots``); a 4xx/5xx is
        not a bug here, just data we can't surface — we report the reason
        instead of raising so the dashboard keeps rendering everything else.
        """
        if self._auto_start and not self._used_since_last_stop and self._ownership.process is None:
            return {"slots": None, "error": None, "state": "on_demand"}
        url = self._base + "/slots"
        try:
            resp = await self._client.get(
                url,
                headers=self._headers(),
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            error = f"{exc.__class__.__name__}: {exc}"
            self._slots_cache = (time.time(), None, error)
            return {"slots": None, "error": error, "url": url}
        if resp.status_code == 501 or resp.status_code == 404:
            error = f"slots endpoint not available (HTTP {resp.status_code}); start llama-server with --slots"
            self._slots_cache = (time.time(), None, error)
            return {"slots": None, "error": error, "url": url}
        if resp.status_code >= 400:
            try:
                detail = resp.text[:200]
            except Exception:
                detail = ""
            error = f"HTTP {resp.status_code}{f': {detail}' if detail else ''}"
            self._slots_cache = (time.time(), None, error)
            return {"slots": None, "error": error, "url": url}
        try:
            data = resp.json()
        except json.JSONDecodeError as exc:
            error = f"invalid JSON: {exc}"
            self._slots_cache = (time.time(), None, error)
            return {"slots": None, "error": error, "url": url}
        if not isinstance(data, list):
            error = "slots response is not a list"
            self._slots_cache = (time.time(), None, error)
            return {"slots": None, "error": error, "url": url}
        # Treat telemetry as untrusted data, not HTML or arbitrary objects.
        numeric_fields = ("id", "id_task", "task_id", "n_past", "n_decoded", "n_predict", "n_ctx")
        sanitized = []
        for raw in data:
            if not isinstance(raw, dict):
                continue
            slot = {key: value for key, value in raw.items() if key in (*numeric_fields, "state", "is_processing")}
            for key in numeric_fields:
                if key not in slot:
                    continue
                value = slot[key]
                if isinstance(value, bool) or not (isinstance(value, int) or isinstance(value, float) and math.isfinite(value)):
                    slot[key] = None
            for nested_key, field in (("prompt", "n_past"), ("params", "n_ctx")):
                nested = raw.get(nested_key)
                value = nested.get(field) if isinstance(nested, dict) else None
                if slot.get(field) is None and isinstance(value, (int, float)) and not isinstance(value, bool) and (isinstance(value, int) or math.isfinite(value)):
                    slot[field] = value
            if not isinstance(slot.get("state"), (str, int)):
                slot["state"] = "-"
            slot["is_processing"] = slot.get("is_processing") is True
            sanitized.append(slot)
        self._slots_cache = (time.time(), sanitized, None)
        return {"slots": sanitized, "error": None, "url": url}

    def slots_cache_snapshot(self) -> Dict[str, Any]:
        """Return the most recent ``fetch_upstream_slots`` result, or empty."""
        cache = self._slots_cache
        if cache is None:
            return {"ts": None, "slots": None, "error": None}
        ts, slots, error = cache
        return {"ts": ts, "slots": slots, "error": error}

    async def fetch_recent_stderr_events(
        self,
        *,
        max_bytes: int = 16384,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Tail the spawned llama-server's stderr log for state-change lines.

        The log lines we surface (prompt processing done / stop processing /
        launch slot / new prompt / errors) come from llama-server itself, so
        even when the proxy thinks "slot acquired" the dashboard can see what
        the upstream is actually doing right now.
        """
        path = self._stderr_log_path()
        failure = self._last_start_failure
        empty: Dict[str, Any] = {
            "path": str(path) if path else None,
            "available": False,
            "mtime": None,
            "size": None,
            "events": [failure] if failure else [],
        }
        if path is None:
            return empty

        checkpoint = self._previous_stderr

        def _tail() -> Tuple[os.stat_result, int, bytes]:
            with open(path, "rb") as fh:
                stat = os.fstat(fh.fileno())
                start = max(0, stat.st_size - max_bytes)
                if start:
                    fh.seek(start - 1)
                    if fh.read(1) != b"\n":
                        fh.readline(max_bytes)
                return stat, fh.tell(), fh.read(max_bytes)

        try:
            stat, offset, raw = await asyncio.to_thread(_tail)
        except FileNotFoundError:
            return empty
        except OSError as exc:
            return {**empty, "error": str(exc)}
        # Captures append across restarts. Only the bytes already present at
        # registration or relaunch belong to history, even in a mixed file.
        boundary = 0
        if checkpoint and os.path.samestat(stat, checkpoint) and stat.st_size >= checkpoint.st_size:
            boundary = checkpoint.st_size

        events: List[Dict[str, Any]] = []
        for raw_line in raw.splitlines(keepends=True):
            offset += len(raw_line)
            line = _ANSI_ESCAPE_RE.sub("", raw_line.decode("utf-8", errors="replace")).rstrip()
            if not line:
                continue
            for kind, pattern in _STDERR_EVENT_PATTERNS:
                m = pattern.search(line)
                if m is None:
                    continue
                ev: Dict[str, Any] = {"type": kind, "text": line}
                if offset <= boundary:
                    ev["historical"] = True
                gd = m.groupdict() if hasattr(m, "groupdict") else {}
                if gd:
                    parsed: Dict[str, Any] = {}
                    for k, v in gd.items():
                        if v is None:
                            continue
                        try:
                            parsed[k] = int(v)
                        except (TypeError, ValueError):
                            parsed[k] = v
                    if parsed:
                        ev["fields"] = parsed
                events.append(ev)
                break
        if failure:
            events.append(failure)
        if limit > 0 and len(events) > limit:
            events = events[-limit:]
        return {
            "path": str(path),
            "available": True,
            "mtime": stat.st_mtime,
            "history_mtime": checkpoint.st_mtime if boundary else None,
            "size": stat.st_size,
            "events": events,
        }

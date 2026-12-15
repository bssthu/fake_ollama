"""Startup-only content persistence policy, inherited by owned workers."""

import os
import sys
from urllib.parse import urlsplit


PRIVACY_MODE_ENV = "FAKE_OLLAMA_PRIVACY_MODE"


def privacy_mode_enabled() -> bool:
    return os.environ.get(PRIVACY_MODE_ENV) == "1"


def configure_privacy_mode(enabled: bool) -> None:
    if enabled:
        os.environ[PRIVACY_MODE_ENV] = "1"
    else:
        os.environ.pop(PRIVACY_MODE_ENV, None)


def privacy_status() -> dict:
    enabled = privacy_mode_enabled()
    return {"enabled": enabled, "content_storage": "memory_only" if enabled else "standard",
            "exports_allowed": not enabled,
            "scope": "application_and_managed_workers"}


def worker_environment(overrides=None) -> dict:
    env = dict(os.environ)
    env.update(overrides or {})
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if privacy_mode_enabled():
        # Native llama-server also accepts runtime options via the environment.
        # Strip them after merging the target environment, including on Windows.
        env = {k: v for k, v in env.items() if not k.upper().startswith("LLAMA_")}
        env[PRIVACY_MODE_ENV] = "1"
        env.update(CUDA_CACHE_DISABLE="1", TORCH_COMPILE_DISABLE="1",
                   TOKENIZERS_PARALLELISM="false")
    return env


def private_generic_argv(target):
    from . import ninfer, strata_private
    return strata_private.launch_argv(target) or ninfer.launch_argv(target)


def backend_privacy_reason(source) -> str | None:
    """Fail closed for external/custom runtimes with unverified persistence."""
    from .config import GenericOpenAITarget
    if isinstance(source, GenericOpenAITarget) and private_generic_argv(source) is not None:
        return None
    if type(source).__name__ != 'LlamaCppTarget':
        return '此后端的内容保存行为尚不可由本服务控制，隐私模式下不可用'
    if (not source.auto_start or source.start_command or not source.binary_path or not source.model_path
            or urlsplit(source.base_url).hostname not in ('127.0.0.1', 'localhost', '::1')):
        return '隐私模式仅支持由本服务直接启动的本地 llama.cpp 标准运行时'
    switches = {'--jinja', '--no-mmap', '--mlock', '--no-warmup', '--no-webui', '--log-disable',
                '--no-context-shift'}
    options = {'--reasoning-format', '--reasoning-budget', '--chat-template', '--threads', '-t',
               '--threads-batch', '-tb', '--prio', '--poll', '--temp', '--top-p', '--top-k',
               '--min-p', '--repeat-penalty', '--seed', '--cache-reuse'}
    try:
        flags = source.extra_argv()
    except ValueError:
        return '无法确认启动参数的隐私约束'
    if not private_args_allowed(flags, switches, options):
        return '自定义启动参数尚未通过无落盘校验，隐私模式下不可用'
    return None


def private_args_allowed(argv, switches, options):
    args = iter(argv)
    for argument in args:
        if not isinstance(argument, str):
            return False
        if argument in switches:
            continue
        name, separator, value = argument.partition('=')
        if name not in options:
            return False
        if not separator:
            value = next(args, None)
        if not isinstance(value, str) or not value:
            return False
        if value.startswith('-') and not value[1:].replace('.', '', 1).isdigit():
            return False
    return True


def require_inline_chat_media(payload):
    """Validate media references on the normalized llama.cpp request before streaming starts."""
    if not privacy_mode_enabled():
        return
    from fastapi import HTTPException
    messages = payload.get('messages')
    if not isinstance(messages, list):
        raise HTTPException(400, 'messages must be an array')
    for message in messages:
        parts = message.get('content') if isinstance(message, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            kind = part.get('type') if isinstance(part, dict) else None
            if kind not in ('image_url', 'audio_url', 'video_url', 'input_audio', 'input_video', 'input_image'):
                continue
            media = part.get(kind)
            values = (media.get('url'), media.get('data')) if isinstance(media, dict) else (media,)
            for value in values:
                if isinstance(value, str) and not value.startswith('data:'):
                    # llama.cpp dispatches by the "http" prefix. Raw base64 has no colon.
                    if value.lstrip().lower().startswith('http') or ':' in value:
                        raise HTTPException(409, '隐私模式仅支持直接传入的媒体数据')


def require_private_backend(source):
    if privacy_mode_enabled() and (reason := backend_privacy_reason(source)):
        from fastapi import HTTPException
        raise HTTPException(409, reason)


def require_standard_mode(detail):
    if privacy_mode_enabled():
        from fastapi import HTTPException
        raise HTTPException(409, detail)


_write_guard_installed = False


def install_worker_write_guard():
    """Deny Python file writes in strict workers, including third-party temp IO.

    Native libraries additionally require their cache/output paths to be disabled;
    this guard does not claim to control OS paging, dumps or external programs.
    """
    global _write_guard_installed
    if not privacy_mode_enabled() or _write_guard_installed:
        return
    def guard(event, args):
        if event == 'open':
            path, mode, flags = args
            writable = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writable and not isinstance(path, int) and str(path).lower() not in ('nul', os.devnull.lower()):
                raise PermissionError('隐私模式禁止模型进程写入文件')
    sys.addaudithook(guard)
    _write_guard_installed = True

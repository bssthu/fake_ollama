"""Pinned Windows Qwen4 profile and isolated NInfer entry point."""

import base64
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple


class Profile(NamedTuple):
    port: int
    context: int

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


ENGINE = Path("runtime/ninfer-windows-x64-cuda13.4-sm89-dc9828dc5d1b/ninfer-serve.exe")
WEIGHTS = "Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer"
TABLE = "Qwen4-Engram-IQ4_NL.ninfer"
MODEL = "qwen4-35b-a3b-uncensored-fast"
PROFILES = {
    MODEL: Profile(21495, 131072),
    MODEL + "-256k": Profile(21496, 262144),
    MODEL + "-512k": Profile(21497, 524288),
}
MANIFEST_SHA256 = "fc1c9dc3a9a9226d59c2da39f6753287e3a9c1c02c2eca413ad22c27a9480544"
PRIVATE_ARGV = {
    model: [sys.executable, "-I", "-B", str(Path(__file__).resolve()), model]
    for model in PROFILES
}
KEY_ENV = "FAKE_OLLAMA_NINFER_KEY"
ADMIN_ENV = "FAKE_OLLAMA_NINFER_ADMIN"


def expert_cache_mib(used_mib: int, model: str = MODEL) -> int:
    # Reserve room for non-expert weights, graph capture, KV and prefill buffers.
    # State and workspace grow by about 293 MiB per additional 128K tokens.
    extra = (PROFILES[model].context // 131072 - 1) * 320
    budget = 20 * 1024 - used_mib - 10240 - extra
    if budget < 0:
        raise RuntimeError("Not enough free VRAM for NInfer within the 20 GiB target")
    return min(budget, 7800)


def arguments(used_mib: int, model: str = MODEL) -> list[str]:
    profile = PROFILES[model]
    return [
        str(ENGINE.resolve()), WEIGHTS, "--ngram-table", TABLE,
        "--model-id", model, "--host", "127.0.0.1", "--port", str(profile.port),
        "--device", "0", "--max-context", str(profile.context), "--max-concurrency", "1",
        "--prefill-chunk", "1024", "--kv-dtype", "int8", "--kv-resident", "32768",
        "--ngram-residency", "ram", "--host-cache-mib", "4096",
        "--expert-residency", "host", "--expert-cache-mib", str(expert_cache_mib(used_mib, model)),
        "--spec", "dflash2", "--draft-tokens", "6", "--draft-min-p", "0.6",
        "--cuda-graph", "--structured-output", "--default-max-tokens", "16384",
        "--vision", "--vision-residency", "overlay", "--vision-max-merged", "512",
    ]


def used_vram_mib() -> int:
    for path in (ENGINE, Path(WEIGHTS), Path(TABLE)):
        if not path.is_file():
            raise FileNotFoundError(path.resolve())
    return int(subprocess.check_output([
        str(Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"), "-i", "0", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10).strip())


def launch_argv(target) -> list[str] | None:
    """Match the shipped profile without running either configured shell command."""
    if len(target.models) != 1:
        return None
    model = target.models[0].wire_id
    if model not in PROFILES:
        return None
    project = Path(__file__).resolve().parents[1].as_posix()
    command = f"{project}/.venv/Scripts/python.exe {project}/services/qwen4_ninfer/serve.py"
    if model != MODEL:
        command += f" --model {model}"
    if (os.name != "nt" or not target.auto_start or not target.cwd or target.manage_external_runtime
            or target.start_command != command or target.stop_command != command + " --stop"
            or target.base_url.rstrip("/") != PROFILES[model].base_url
            or target.health_path != "/health"):
        return None
    root = Path(target.cwd)
    if not root.is_absolute() or root.drive.startswith("\\\\"):
        return None
    try:
        if all((root / name).is_file() for name in (ENGINE, WEIGHTS, TABLE)):
            manifest(root)
            return PRIVATE_ARGV[model].copy()
    except (OSError, ValueError):
        pass
    return None


def manifest(root: Path) -> bytes:
    data = (root / ENGINE.parent / "SHA256SUMS.txt").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unrecognised NInfer runtime manifest")
    return data


def verify_runtime(root: Path) -> None:
    # Check the launcher and its CUDA/FFmpeg libraries once per cold start.
    for entry in manifest(root).decode("utf-8").splitlines():
        digest, name = entry.split(maxsplit=1)
        if name != ENGINE.name and not name.endswith(".dll"):
            continue
        actual = hashlib.sha256()
        with (root / ENGINE.parent / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError(f"NInfer runtime checksum mismatch: {name}")


def private_environment() -> dict[str, str]:
    # NVML on Windows needs the Program Files locations when initialising the driver.
    keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE", "APPDATA",
            "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
            "LOCALAPPDATA", "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    env.update(PATH=str(Path(os.environ["SystemRoot"]) / "System32"),
               CUDA_CACHE_DISABLE="1", HF_HUB_OFFLINE="1")
    return env


def inline_image(url) -> bool:
    """Limit the native format detector to inline raster images, including tool results."""
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return False
    header, separator, data = url.partition(",")
    if not separator or not header.endswith(";base64"):
        return False
    try:
        magic = base64.b64decode(data[:16], validate=True)
    except ValueError:
        return False
    return (magic.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM"))
            or (magic.startswith(b"RIFF") and magic[8:12] == b"WEBP"))


def private_main(model: str) -> int:
    if os.environ.get("FAKE_OLLAMA_PRIVACY_MODE") != "1":
        raise RuntimeError("Private NInfer worker requires privacy mode")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from privacy import install_worker_write_guard
    install_worker_write_guard()
    api_key, admin_key = os.environ[KEY_ENV], os.environ[ADMIN_ENV]
    env = private_environment()
    os.environ.clear()
    os.environ.update(env)
    verify_runtime(Path.cwd())
    # No config files, request logs, slot saves or disk KV tier.
    args = arguments(used_vram_mib(), model) + [
        "--no-webui", "--log-level", "off", "--device-profile", "off",
        "--media-cache-mib", "0", "--media-urls", "0",
        "--api-key", api_key, "--admin-token", admin_key,
    ]
    return subprocess.run(args, env=env, stdin=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    raise SystemExit(private_main(sys.argv[1]))

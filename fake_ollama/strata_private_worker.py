"""Start the pinned Strata HTTP service with only the text engine and in-memory chat."""

import os
from pathlib import Path
import sys


def configure_environment(key):
    # Keep the Windows loader, device selection and ordinary CPU scheduling.
    # Native diagnostics, profiling hooks and inherited credentials stay out of the engine.
    keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
            "PROGRAMFILES(X86)", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS", "FAKE_OLLAMA_PRIVACY_MODE"}
    for name in tuple(os.environ):
        if name.upper() not in keep:
            del os.environ[name]
    os.environ.update(STRATA_API_KEY=key, STRATA_KEEP_LEFTOVERS="1", STRATA_NO_PRESET="1",
                      CUDA_CACHE_DISABLE="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")


def main():
    package = Path(__file__).resolve().parent
    runtime = Path.cwd() / "runtime"
    # The bundled interpreter has Strata's dependencies, not the gateway package.
    sys.path.insert(0, str(package))
    from privacy import install_worker_write_guard, privacy_mode_enabled

    if not privacy_mode_enabled():
        raise RuntimeError("private Strata worker requires privacy mode")
    install_worker_write_guard()
    configure_environment(os.environ["FAKE_OLLAMA_STRATA_KEY"])

    sys.path.insert(0, str(runtime))
    from serve import server
    return server.main(["--engine", "strata", "--offline", "--host", "127.0.0.1",
                        "--port", sys.argv[1], "--config", str(package / "strata_private.json")])


if __name__ == "__main__":
    raise SystemExit(main())

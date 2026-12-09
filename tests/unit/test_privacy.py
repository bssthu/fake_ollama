"""Privacy must close existing request logs and prevent later re-enabling."""

from fake_ollama.privacy import PRIVACY_MODE_ENV, configure_privacy_mode
from fake_ollama.config import LlamaCppTarget
from fake_ollama.privacy import backend_privacy_reason
from fake_ollama.process_utils import _common_kwargs
from fake_ollama.request_data_log import (
    configure_request_data_logging,
    log_data_event,
    request_data_log_path,
    request_data_logging_enabled,
)


def test_privacy_closes_existing_request_log_and_blocks_reconfiguration(tmp_path, monkeypatch):
    monkeypatch.delenv(PRIVACY_MODE_ENV, raising=False)
    existing = tmp_path / "existing.jsonl"
    ignored = tmp_path / "ignored" / "requests.jsonl"
    try:
        configure_request_data_logging(str(existing))
        log_data_event("before_privacy", body="old content")
        before = existing.read_bytes()

        configure_privacy_mode(True)
        log_data_event("after_privacy", body="private content")
        configure_request_data_logging(str(ignored))
        assert not request_data_logging_enabled()
        assert request_data_log_path() is None
        assert existing.read_bytes() == before
        assert not ignored.parent.exists()

        configure_privacy_mode(False)
        configure_request_data_logging(str(existing))
        log_data_event("normal_again", body="new content")
        assert "new content" in existing.read_text(encoding="utf-8")
    finally:
        configure_request_data_logging(None)


def test_native_worker_environment_cannot_override_privacy(monkeypatch):
    monkeypatch.setenv(PRIVACY_MODE_ENV, '1')
    monkeypatch.setenv('LLAMA_ARG_LOG_FILE', 'inherited.log')
    override = {'llama_arg_log_file': 'custom.log', PRIVACY_MODE_ENV: '0', 'PATH': 'runtime'}
    env = _common_kwargs(None, override, None)['env']
    assert not any(key.upper().startswith('LLAMA_') for key in env)
    assert env[PRIVACY_MODE_ENV] == '1'
    assert env['PATH'] == 'runtime'
    monkeypatch.delenv(PRIVACY_MODE_ENV)
    assert _common_kwargs(None, override, None)['env'] == override


def test_privacy_requires_launchable_argv_and_validates_actual_arguments():
    target = LlamaCppTarget(model='sample', auto_start=True, binary_path='llama-server')
    assert backend_privacy_reason(target)
    target.model_path = 'model.gguf'
    target.extra_args = '--jinja --reasoning-budget -1 --threads=4'
    assert backend_privacy_reason(target) is None
    assert target.synthesize_start_argv()[-4:] == target.extra_argv()
    for invalid in ('"--log-file" sample.log', '--threads', '--jinja filename'):
        target.extra_args = invalid
        assert backend_privacy_reason(target)

"""Sentry is off in CI (no DSN), so an SDK upgrade that rejects an option would only crash in production."""
import sentry_sdk
from sentry_sdk.transport import Transport

from app.core import observability


class _Drop(Transport):
    def capture_envelope(self, envelope):
        pass


def test_sentry_init_accepts_our_options(monkeypatch):
    real_init = sentry_sdk.init
    # the real init validates every option; a no-op transport keeps envelopes from trying the (fake) DSN host
    monkeypatch.setattr(sentry_sdk, "init", lambda **kw: real_init(transport=_Drop, **kw))
    monkeypatch.setenv("SENTRY_DSN", "https://public@example.invalid/1")
    try:
        assert observability.init_sentry()
        dc = sentry_sdk.get_client().options["data_collection"]
        assert dc["user_info"] is False and dc["http_bodies"] == [] and dc["cookies"] == {"mode": "off"}
    finally:
        monkeypatch.delenv("SENTRY_DSN")   # init(dsn=None) falls back to $SENTRY_DSN: clear it first
        real_init(dsn=None)                # leave no live client behind for other tests


def test_sentry_off_without_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert observability.init_sentry() is False

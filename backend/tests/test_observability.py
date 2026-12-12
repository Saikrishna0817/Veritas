"""Sentry is off in CI (no DSN), so an SDK upgrade that rejects an option would only crash in production."""
import sentry_sdk

from app.core import observability


def test_sentry_init_accepts_our_options(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@example.invalid/1")
    try:
        assert observability.init_sentry()
        dc = sentry_sdk.get_client().options["data_collection"]
        assert dc["user_info"] is False and dc["http_bodies"] == [] and dc["cookies"] == {"mode": "off"}
    finally:
        sentry_sdk.init(dsn=None)   # leave no live client behind for other tests


def test_sentry_off_without_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert observability.init_sentry() is False

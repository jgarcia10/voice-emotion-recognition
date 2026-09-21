import pytest
import requests

from ser.data import download as dl


class _FakeResponse:
    def __init__(self, status_code, json_data=None):
        self.status_code = status_code
        self._json = json_data
        self.headers = {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def close(self):
        self.closed = True

    def json(self):
        return self._json


def test_get_retries_on_429_then_succeeds(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return _FakeResponse(429)
        return _FakeResponse(200, json_data={"ok": True})

    monkeypatch.setattr(dl.requests, "get", fake_get)
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)

    r = dl._get("http://example.com/api")

    assert r.json() == {"ok": True}
    assert len(calls) == 2


def test_get_raises_after_exhausting_retries(monkeypatch):
    def fake_get(url, **kwargs):
        return _FakeResponse(503)

    monkeypatch.setattr(dl.requests, "get", fake_get)
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)

    with pytest.raises(requests.HTTPError):
        dl._get("http://example.com/api", retries=2)

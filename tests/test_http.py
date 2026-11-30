import os
import time

import pytest
import requests

from secsearch import http
from secsearch.http import HttpError, MissingUserAgent, RateLimitedClient, fetch_cached, write_atomic
from tests.conftest import TEST_UA, FakeResponse, FakeSession

URL = "https://www.sec.gov/test"


def test_missing_user_agent_raises(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(MissingUserAgent):
        RateLimitedClient(session=FakeSession({}))


def test_user_agent_without_email_raises(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "just a name")
    with pytest.raises(MissingUserAgent):
        RateLimitedClient(session=FakeSession({}))


def test_user_agent_from_env_sets_header(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", TEST_UA)
    session = FakeSession({})
    RateLimitedClient(session=session)
    assert session.headers["User-Agent"] == TEST_UA


def test_retries_on_429_then_succeeds(make_client, monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    client, session = make_client({URL: [FakeResponse(429, headers={"Retry-After": "3"}),
                                         FakeResponse(503), FakeResponse(200, b"ok")]})
    assert client.get(URL).content == b"ok"
    assert len(session.calls) == 3
    assert sleeps == [3.0, 2.0]          # Retry-After first, then backoff ** 1


def test_retries_on_network_error(make_client, monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    client, _ = make_client({URL: [requests.ConnectionError("down"), FakeResponse(200, b"ok")]})
    assert client.get(URL).content == b"ok"


def test_gives_up_after_retries(make_client, monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)
    client, session = make_client({URL: [FakeResponse(500)]}, retries=2)
    with pytest.raises(HttpError, match="after 3 attempts"):
        client.get(URL)
    assert len(session.calls) == 3


@pytest.mark.parametrize("status", [403, 404, 400])
def test_no_retry_on_client_errors(make_client, status):
    client, session = make_client({URL: [FakeResponse(status)]})
    with pytest.raises(HttpError):
        client.get(URL)
    assert len(session.calls) == 1


def test_throttle_spaces_requests(make_client, monkeypatch):
    clock = [100.0]
    sleeps = []
    monkeypatch.setattr(http.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    client, _ = make_client({URL: b"ok"}, max_per_second=8)
    for _ in range(3):
        client.get(URL)
    assert sleeps == pytest.approx([0.125, 0.25])


def test_fetch_cached_hits_disk_without_network(make_client, tmp_path):
    client, session = make_client({URL: b"payload"})
    path = tmp_path / "sub" / "file.bin"
    assert fetch_cached(client, URL, path) == b"payload"
    assert fetch_cached(client, URL, path) == b"payload"
    assert len(session.calls) == 1
    assert path.read_bytes() == b"payload"


def test_fetch_cached_refetches_when_stale(make_client, tmp_path):
    client, session = make_client({URL: b"new"})
    path = tmp_path / "file.json"
    path.write_bytes(b"old")
    old = time.time() - 10 * 86400
    os.utime(path, (old, old))
    assert fetch_cached(client, URL, path, max_age_days=7) == b"new"
    assert len(session.calls) == 1


def test_write_atomic_leaves_no_partial_file(tmp_path):
    write_atomic(tmp_path / "a.txt", b"data")
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]

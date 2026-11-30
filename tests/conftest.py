"""Shared test helpers. Tests never touch the network: real sockets and requests sessions are blocked."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
import requests

from secsearch.http import RateLimitedClient

FIXTURES = Path(__file__).parent / "fixtures"
TEST_UA = "Test User test@example.com"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise RuntimeError("Network access is not allowed in tests")

    monkeypatch.setattr(requests.Session, "request", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)


class FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self.content.decode("utf-8")

    def json(self):
        return json.loads(self.content)


class FakeSession:
    """Answers GETs from a {url: response or [responses...]} map and records every call."""

    def __init__(self, routes: dict[str, object]):
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.calls: list[str] = []

    def get(self, url: str, timeout: float | None = None):
        self.calls.append(url)
        if url not in self.routes:
            return FakeResponse(404)
        answer = self.routes[url]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, FakeResponse):
            return answer
        if isinstance(answer, Path):
            return FakeResponse(200, answer.read_bytes())
        return FakeResponse(200, answer if isinstance(answer, bytes) else str(answer).encode())


@pytest.fixture
def make_client():
    def factory(routes: dict[str, object], **kwargs) -> tuple[RateLimitedClient, FakeSession]:
        session = FakeSession(routes)
        kwargs.setdefault("max_per_second", 0)
        return RateLimitedClient(user_agent=TEST_UA, session=session, **kwargs), session

    return factory

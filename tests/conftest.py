from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from diffbot import DiffbotAsync

TOKEN = "tok-SECRET-1234567890"


class Recorder:
    def __init__(self, responder: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._responder = responder

    @property
    def count(self) -> int:
        return len(self.requests)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def json_body(self) -> Any:
        return json.loads(self.last.content)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)


def make_client(handler: Callable[[httpx.Request], httpx.Response]) -> tuple[DiffbotAsync, Recorder]:
    rec = Recorder(handler)
    return DiffbotAsync(token=TOKEN, transport=httpx.MockTransport(rec), retry=False), rec


def json_response(data: Any, status: int = 200, **kw: Any) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, json=data, **kw)


def sse(*chunks: str) -> str:
    body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks)
    return body + "data: [DONE]\n\n"


async def run(tool: Any, **args: Any) -> Any:
    result = await tool.invoke(arguments=args)
    return json.loads(result[0].text)


@pytest.fixture(autouse=True)
def _clean_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    if request.node.get_closest_marker("live"):
        return  # live tests need the real token
    monkeypatch.delenv("DIFFBOT_API_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def token() -> str:
    return TOKEN

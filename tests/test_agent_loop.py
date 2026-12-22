from __future__ import annotations

from typing import Any

import httpx
from agent_framework import Agent, BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message

from agent_framework_diffbot import DEFAULT_TOOL_NAMES, DiffbotTools
from tests.conftest import json_response, make_client


class StubChatClient(FunctionInvocationLayer, BaseChatClient):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__()
        self.seen_tools: list[str] = []
        self.function_results: list[str] = []

    async def _inner_get_response(self, *, messages: Any, stream: bool, options: Any, **kwargs: Any) -> Any:
        self.seen_tools = [getattr(t, "name", "") for t in (options.get("tools") or [])]
        results = [c for m in messages for c in m.contents if c.type == "function_result"]
        if not results:
            call = Content.from_function_call(call_id="c1", name="diffbot_web_search", arguments={"query": "diffbot"})
            resp = ChatResponse(messages=[Message(role="assistant", contents=[call])])
        else:
            self.function_results = [str(c.result) for c in results]
            resp = ChatResponse(messages=[Message(role="assistant", contents=["done: " + self.function_results[0]])])
        if stream:
            raise NotImplementedError
        return resp


async def test_agent_calls_tool():
    client, rec = make_client(
        json_response({"search_results": [{"pageUrl": "https://a", "title": "Diffbot KG", "content": "c"}]})
    )
    stub = StubChatClient()
    agent = Agent(client=stub, tools=DiffbotTools(client=client).tools())
    resp = await agent.run("find diffbot")
    assert rec.count == 1
    assert "Diffbot KG" in resp.text
    assert set(DEFAULT_TOOL_NAMES) <= set(stub.seen_tools)


async def test_tool_error_surfaces_generic_message():
    client, rec = make_client(lambda r: httpx.Response(401, json={"error": "no"}))
    stub = StubChatClient()
    agent = Agent(client=stub, tools=DiffbotTools(client=client).tools())
    resp = await agent.run("find diffbot")
    assert rec.count == 1
    assert "Error: Function failed." in stub.function_results[0]
    assert resp.text

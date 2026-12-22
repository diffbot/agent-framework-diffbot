import os

import pytest

from agent_framework_diffbot import DiffbotTools

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("DIFFBOT_API_TOKEN"), reason="DIFFBOT_API_TOKEN not set"),
]


async def _call(name: str, **args):
    async with DiffbotTools() as d:
        tool = next(t for t in d.tools() if t.name == name)
        result = await tool.invoke(arguments=args)
        return result[0].text


async def test_web_search():
    assert "results" in await _call("diffbot_web_search", query="Diffbot knowledge graph")


async def test_extract():
    assert await _call("diffbot_extract", url="https://www.diffbot.com")


async def test_org_search():
    assert "Diffbot" in await _call("diffbot_search_organizations", name="Diffbot")


async def test_news_search():
    assert "results" in await _call("diffbot_search_news", mentions="Diffbot")


async def test_ask():
    assert await _call("diffbot_ask", question="What does Diffbot do? Answer in one sentence.")

"""Live smoke tests: one call per tool against the real API. Run with ``pytest -m live``.

They need ``DIFFBOT_API_TOKEN`` and fail without it. They never run on pull requests.
"""

import json
from typing import Any

import pytest

from agent_framework_diffbot import DiffbotTools

pytestmark = pytest.mark.live


async def _call(tool_name: str, /, **args: Any) -> dict[str, Any]:
    async with DiffbotTools(max_results=3) as d:
        tool = next(t for t in d.tools(include_dql=True) if t.name == tool_name)
        result = await tool.invoke(arguments=args)
        return json.loads(result[0].text)


async def test_extract():
    out = await _call("diffbot_extract", url="https://www.diffbot.com")
    assert len(out["content"]) >= 200


async def test_web_search():
    out = await _call("diffbot_web_search", query="Diffbot knowledge graph")
    assert any(r.get("url") and r.get("content") for r in out["results"])


async def test_org_search():
    out = await _call("diffbot_search_organizations", industry="Software Companies", country="United States")
    assert out["results"]
    assert any("Software Companies" in r.get("industries", []) for r in out["results"])


async def test_people_search():
    out = await _call("diffbot_search_people", employer="Microsoft", title="CEO")
    assert any(
        "microsoft" in job.get("employer", "").lower()
        for r in out["results"]
        for job in r.get("currentEmployments", [])
    )


async def test_news_search():
    out = await _call("diffbot_search_news", mentions="Microsoft")
    assert any(r.get("title") and r.get("pageUrl") for r in out["results"])


async def test_dql():
    out = await _call("diffbot_dql", query='type:Organization name:"Diffbot"')
    assert out["hits"] > 0
    assert any(r.get("name") and r.get("diffbotUri") for r in out["results"])


async def test_ask():
    out = await _call("diffbot_ask", question="What does Diffbot do? Answer in one sentence.")
    assert out["answer"].strip()
    assert "<think>" not in out["answer"]

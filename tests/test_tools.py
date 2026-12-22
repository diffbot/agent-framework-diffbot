import logging

import httpx
import pytest
from agent_framework.exceptions import ToolExecutionException

from agent_framework_diffbot import (
    DiffbotTools,
    ask_tool,
    dql_tool,
    extract_tool,
    news_search_tool,
    organization_search_tool,
    person_search_tool,
    web_search_tool,
)
from tests.conftest import TOKEN, json_response, make_client, run, sse

ORG = {
    "type": "Organization",
    "name": "Diffbot",
    "diffbotUri": "https://diffbot.com/entity/EX",
    "description": "d" * 900,
    "nbEmployees": 80,
    "revenue": {"value": 1000, "currency": "USD"},
    "categories": [{"name": f"C{i}"} for i in range(8)],
    "location": {"city": {"name": "Menlo Park"}, "country": {"name": "USA"}},
    "secretField": "should not appear",
}
PERSON = {
    "type": "Person",
    "name": "Mike Tung",
    "employments": [
        {"employer": {"name": "Old"}, "title": "Eng", "isCurrent": False},
        {"employer": {"name": "Diffbot"}, "title": "CEO", "isCurrent": True},
    ],
    "extra": 1,
}
ARTICLE = {"type": "Article", "title": "T", "pageUrl": "https://x", "text": "t" * 3000, "date": {"str": "d2026"}}


def kg(*entities):
    return {"hits": len(entities), "data": [{"score": 1, "entity": e} for e in entities]}


def schema_props(tool):
    return set(tool.parameters()["properties"])


async def test_web_search():
    resp = {"search_results": [{"pageUrl": "https://a", "title": "A", "content": "c" * 5000, "date": "2026"}]}
    client, rec = make_client(json_response(resp))
    tool = web_search_tool(client, max_results=3)
    assert schema_props(tool) == {"query"}
    assert tool.parameters()["required"] == ["query"]
    out = await run(tool, query="diffbot")
    req = rec.last
    assert req.url.host == "llm.diffbot.com" and req.url.path == "/api/v1/web_search"
    assert req.url.params["text"] == "diffbot" and req.url.params["size"] == "3"
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    r = out["results"][0]
    assert r["title"] == "A" and r["url"] == "https://a" and len(r["content"]) <= 20_000 // 3


async def test_extract_analyze():
    obj = {"pageUrl": "https://e.com/", "title": "Hi", "type": "article", "content": "x" * 2000}
    client, rec = make_client(json_response({"objects": [obj]}))
    tool = extract_tool(client, max_content_chars=1000)
    assert len(tool.parameters()["properties"]["page_type"]["enum"]) == 9
    out = await run(tool, url="https://e.com")
    assert rec.last.url.path == "/v3/analyze"
    assert rec.last.url.params["mode"] == "llm"
    assert rec.last.url.params["url"] == "https://e.com"
    assert out["truncated"] is True and len(out["content"]) == 1000 and out["title"] == "Hi"


async def test_extract_typed_and_empty():
    client, rec = make_client(json_response({"objects": [{"title": "P", "html": "<b>", "links": []}]}))
    out = await run(extract_tool(client), url="https://e.com/p", page_type="product")
    assert rec.last.url.path == "/v3/product" and "mode" not in rec.last.url.params
    assert out["object"] == {"title": "P"}
    client, _ = make_client(json_response({"objects": []}))
    assert (await run(extract_tool(client), url="https://e.com"))["note"] == "No content extracted."


async def test_extract_rejects_bad_url():
    client, rec = make_client(json_response({}))
    for bad in ("file:///etc/passwd", "javascript:alert(1)", "ftp://x/y", "http://a b"):
        with pytest.raises(Exception) as ei:
            await extract_tool(client).invoke(arguments={"url": bad})
        assert not isinstance(ei.value, ToolExecutionException)
    assert rec.count == 0


async def test_org_search():
    client, rec = make_client(json_response(kg(ORG)))
    tool = organization_search_tool(client, max_results=5)
    out = await run(tool, name="Diffbot", country="USA")
    body = rec.json_body()
    assert body["query"] == 'type:Organization name:"Diffbot" location.country.name:"USA"'
    assert body["size"] == 5
    assert rec.last.url.path == "/kg/v3/dql"
    r = out["results"][0]
    assert "secretField" not in r and len(r["description"]) == 500
    assert len(r["industries"]) == 5 and r["city"] == "Menlo Park"
    assert r["revenue"] == {"value": 1000, "currency": "USD"}


async def test_person_search():
    client, rec = make_client(json_response(kg(PERSON)))
    out = await run(person_search_tool(client), employer="Diffbot", title="CEO")
    assert rec.json_body()["query"] == (
        'type:Person employments.{employer.name:"Diffbot" title:"CEO" isCurrent:true} sortBy:importance'
    )
    r = out["results"][0]
    assert r["currentEmployments"] == [{"employer": "Diffbot", "title": "CEO"}]
    assert "extra" not in r


async def test_news_search():
    client, rec = make_client(json_response(kg(ARTICLE)))
    out = await run(news_search_tool(client), mentions="Diffbot", since="2026-01-01")
    assert rec.json_body()["query"] == 'type:Article tags.label:"Diffbot" date>="2026-01-01" sortBy:date'
    r = out["results"][0]
    assert len(r["text"]) == 1000 and r["date"] == "d2026"


async def test_dql_passthrough():
    client, rec = make_client(json_response(kg(ORG, ARTICLE, {"type": "Other", "name": "n", "zz": 1})))
    out = await run(dql_tool(client), query="type:Organization name:x", offset=20)
    body = rec.json_body()
    assert body["query"] == "type:Organization name:x" and body["from"] == 20
    assert out["results"][2] == {"type": "Other", "name": "n"}
    await run(dql_tool(client), query="type:Organization")
    assert "from" not in rec.json_body()


def _sse_client(text):
    return make_client(lambda r: httpx.Response(200, text=text, headers={"content-type": "text/event-stream"}))


async def test_ask():
    client, rec = _sse_client(sse("<think>hmm</think>Hel", "lo"))
    out = await run(ask_tool(client), question="hi")
    assert out == {"answer": "Hello"}
    body = rec.json_body()
    assert body["stream"] is True and "response_format" not in body


async def test_ask_json():
    client, rec = _sse_client(sse('{"a":1}'))
    out = await run(ask_tool(client), question="hi", json_schema={"type": "object"})
    assert out == {"answer": {"a": 1}}
    assert rec.json_body()["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    ("factory", "args"),
    [
        (web_search_tool, {"query": "x", "extra": 1}),
        (organization_search_tool, {"name": "a\nb"}),
        (organization_search_tool, {}),
        (organization_search_tool, {"min_employees": 10, "max_employees": 1}),
        (person_search_tool, {}),
        (news_search_tool, {"language": "en"}),
        (news_search_tool, {"mentions": "x", "language": "english"}),
        (news_search_tool, {"mentions": "x", "since": "2026-02-01", "until": "2026-01-01"}),
        (dql_tool, {"query": "type:Organization", "offset": -1}),
    ],
)
async def test_validation_never_hits_network(factory, args):
    client, rec = make_client(json_response({}))
    with pytest.raises(Exception) as ei:
        await factory(client).invoke(arguments=args)
    assert not isinstance(ei.value, ToolExecutionException)
    assert rec.count == 0


async def test_token_never_logged(caplog):
    # Our own loggers must never include the token (httpx request logs are covered in test_logging.py).
    caplog.set_level(logging.DEBUG, logger="agent_framework_diffbot")
    caplog.set_level(logging.DEBUG, logger="agent_framework")
    client, _ = make_client(
        lambda r: httpx.Response(
            200,
            json={"search_results": [], "objects": [], **kg(ORG)},
        )
    )
    tools = DiffbotTools(client=client).tools(include_dql=True)
    args = {
        "diffbot_web_search": {"query": "x"},
        "diffbot_extract": {"url": "https://e.com"},
        "diffbot_search_organizations": {"name": "x"},
        "diffbot_search_people": {"name": "x"},
        "diffbot_search_news": {"mentions": "x"},
        "diffbot_dql": {"query": "type:Organization"},
    }
    for t in tools:
        if t.name in args:
            await t.invoke(arguments=args[t.name])
    ours = [r.getMessage() for r in caplog.records if r.name.startswith("agent_framework")]
    assert ours
    assert TOKEN not in "\n".join(ours)

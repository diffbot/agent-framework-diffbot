import datetime as dt
import json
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
from agent_framework_diffbot import _tools as tools_module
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
    assert len(r["text"]) == 1000 and r["date"] == "2026"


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
    assert out == {"answer": "Hello", "truncated": False}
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


async def _raw(tool, **args):
    return (await tool.invoke(arguments=args))[0].text


@pytest.mark.parametrize(
    ("dates", "archive"),
    [
        ({"since": "2025-01-01"}, True),
        ({"until": "2024-02-01"}, True),
        ({"since": "2026-05-01"}, False),
        ({"since": "2025-01-01", "until": "2026-06-01"}, True),
        ({}, False),
    ],
)
async def test_news_search_archive(monkeypatch, dates, archive):
    monkeypatch.setattr(tools_module, "_today", lambda: dt.date(2026, 6, 15))
    client, rec = make_client(json_response(kg(ARTICLE)))
    out = await run(news_search_tool(client), mentions="Diffbot", **dates)
    assert rec.count == 1 and out["returned"] == 1
    assert rec.last.url.path == "/kg/v3/dql" and rec.last.url.params["token"] == TOKEN
    assert ("searchArchive" in rec.last.url.params) is archive
    assert ("searchArchive" in rec.json_body()) is archive
    assert rec.json_body()["size"] == 10


async def test_news_search_note():
    resp = {**kg(), "rewrites": [{"reason": "Limited to the last 6 months."}]}
    client, _ = make_client(json_response(resp))
    out = await run(news_search_tool(client), mentions="Diffbot")
    assert out["note"] == "Limited to the last 6 months."
    assert out["results"] == [] and out["returned"] == 0 and out["truncated"] is False


async def test_extract_typed_is_limited():
    post = {"text": "p" * 500, "html": "<p>", "images": [{"url": "u", "links": ["x"]}]}
    obj = {"title": "T", "posts": [dict(post) for _ in range(500)], "dom": "<d>"}
    client, _ = make_client(json_response({"objects": [obj]}))
    raw = await _raw(extract_tool(client), url="https://e.com/d", page_type="discussion")
    out = json.loads(raw)
    assert len(raw) <= 20_000 and out["truncated"] is True
    assert '"html"' not in raw and '"dom"' not in raw and '"links"' not in raw
    assert out["object"]["title"] == "T" and len(out["object"]["posts"]) > 1


@pytest.mark.parametrize(
    "obj",
    [
        {"text": "\n" * 50_000},
        {"posts": [{"text": "p" * 50_000}]},
        {f"field{i}": "v" * 40 for i in range(500)},
        {"specs": {f"field{i}": i for i in range(5000)}, "title": "T"},
        {"items": [[["n" * 200] * 20] * 20] * 20},
    ],
)
async def test_extract_typed_limit_shapes(obj):
    client, _ = make_client(json_response({"objects": [obj]}))
    raw = await _raw(extract_tool(client, max_content_chars=1000), url="https://e.com", page_type="article")
    assert len(raw) <= 1000 and json.loads(raw)["truncated"] is True


async def test_search_results_are_limited():
    article = {**ARTICLE, "title": "T" * 100, "text": "t" * 3000}
    client, _ = make_client(json_response(kg(*[article] * 50)))
    raw = await _raw(news_search_tool(client, max_results=50), mentions="x")
    out = json.loads(raw)
    assert len(raw) <= 20_000 and out["truncated"] is True
    assert out["returned"] == len(out["results"]) and 1 < out["returned"] < 50
    assert len(out["results"][0]["text"]) == 1000  # whole records


@pytest.mark.parametrize("factory", [organization_search_tool, person_search_tool])
async def test_first_record_larger_than_limit_is_shrunk(factory):
    entity = {"name": "N", "summary": "s" * 900, "description": "d" * 900}
    client, _ = make_client(json_response(kg(entity, entity)))
    raw = await _raw(factory(client, max_content_chars=1000), name="N")
    out = json.loads(raw)
    assert len(raw) <= 1000 and out["returned"] == 1 and out["truncated"] is True
    assert out["results"][0]["name"] == "N"


async def test_summary_is_cut():
    client, _ = make_client(json_response(kg({**ORG, "summary": "s" * 900})))
    out = await run(organization_search_tool(client), name="x")
    assert len(out["results"][0]["summary"]) == 500


async def test_web_search_keeps_all_results_within_limit():
    result = {"pageUrl": "https://a/" + "p" * 100, "title": "A", "content": 'c\n"' * 5000}
    client, _ = make_client(json_response({"search_results": [result] * 10}))
    raw = await _raw(web_search_tool(client), query="x")
    out = json.loads(raw)
    assert len(raw) <= 20_000 and out["returned"] == 10 and out["truncated"] is False


async def test_oversized_ask_answers():
    client, _ = _sse_client(sse(json.dumps({"a": "x" * 2000})))
    with pytest.raises(ToolExecutionException, match="character limit"):
        await run(ask_tool(client, max_content_chars=1000), question="q", json_schema={"type": "object"})
    client, _ = _sse_client(sse("x" * 2000))
    out = await run(ask_tool(client, max_content_chars=1000), question="q")
    assert len(out["answer"]) == 1000 and out["truncated"] is True


async def test_past_jobs_are_not_current():
    person = {"name": "P", "employments": [{"employer": {"name": "Acme"}, "title": "CEO", "isCurrent": False}]}
    client, _ = make_client(json_response(kg(person)))
    r = (await run(person_search_tool(client), name="P"))["results"][0]
    assert "currentEmployments" not in r
    assert r["pastEmployments"] == [{"employer": "Acme", "title": "CEO"}]


async def test_searched_job_comes_first():
    jobs = [{"employer": {"name": f"Board {i}"}, "title": "Director", "isCurrent": True} for i in range(4)]
    jobs.append({"employer": {"name": "Acme Inc"}, "title": "CEO", "isCurrent": True})
    client, _ = make_client(json_response(kg({"name": "P", "employments": jobs})))
    for args in ({"employer": "acme"}, {"title": "CEO"}):
        r = (await run(person_search_tool(client), **args))["results"][0]
        assert len(r["currentEmployments"]) == 3
        assert r["currentEmployments"][0] == {"employer": "Acme Inc", "title": "CEO"}


@pytest.mark.parametrize("field", ["min_revenue_usd", "max_revenue_usd"])
@pytest.mark.parametrize("value", [json.loads("1e999"), 1e300])
async def test_huge_revenue_is_rejected(field, value):
    client, rec = make_client(json_response(kg()))
    with pytest.raises(Exception) as ei:
        await organization_search_tool(client).invoke(arguments={field: value})
    assert not isinstance(ei.value, ToolExecutionException)
    assert rec.count == 0


async def test_dql_facet_rows():
    client, _ = make_client(json_response({"hits": 7, "data": [{"value": "Germany", "count": 4}]}))
    out = await run(dql_tool(client), query="type:Organization facet:location.country.name")
    assert out["results"] == [{"value": "Germany", "count": 4}]


async def test_dates_drop_the_d_prefix():
    org = {**ORG, "foundingDate": {"str": "d2008-01-01"}}
    client, _ = make_client(json_response(kg(org, {**ARTICLE, "date": {"str": "d2026-12-01T10:00"}})))
    out = await run(dql_tool(client), query="type:Organization")
    assert out["results"][0]["foundingDate"] == "2008-01-01"
    assert out["results"][1]["date"] == "2026-12-01T10:00"


@pytest.mark.parametrize("page_type", ["analyze", "product"])
async def test_extract_reports_omitted_objects(page_type):
    client, _ = make_client(json_response({"objects": [{"content": "c"}, {}, {}]}))
    out = await run(extract_tool(client), url="https://e.com", page_type=page_type)
    assert out["omittedObjects"] == 2


async def test_unclosed_think_block_is_removed():
    client, _ = _sse_client(sse("Answer.<think>secret reasoning"))
    assert (await run(ask_tool(client), question="q"))["answer"] == "Answer."
    client, _ = _sse_client(sse("<think>secret reasoning"))
    with pytest.raises(ToolExecutionException, match="empty answer"):
        await run(ask_tool(client), question="q")


@pytest.mark.parametrize(("factory", "field"), [(web_search_tool, "query"), (ask_tool, "question")])
async def test_blank_text_is_rejected(factory, field):
    client, rec = make_client(json_response({}))
    with pytest.raises(Exception) as ei:
        await factory(client).invoke(arguments={field: "   "})
    assert not isinstance(ei.value, ToolExecutionException)
    assert rec.count == 0


@pytest.mark.parametrize(
    "url",
    [
        "https://",
        "http:/a.com",
        "http://[::1",
        "tel:123",
        "gopher:x",
        "mailto:a@b.com",
        "https://u:p@a.com/",
        "http://localhost/",
        "localhost:8080",
        "http://api.localhost./x",
        "http://169.254.169.254/",
        "http://127.0.0.1/",
        "http://127.1/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://10.0.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://a.com:port/",
        "http://a.com\\@localhost/",
        "/etc/passwd",
    ],
)
async def test_extract_rejects_unsafe_url(url):
    client, rec = make_client(json_response({}))
    with pytest.raises(Exception) as ei:
        await extract_tool(client).invoke(arguments={"url": url})
    assert not isinstance(ei.value, ToolExecutionException)
    assert rec.count == 0


@pytest.mark.parametrize(
    ("url", "sent"),
    [
        ("HTTPS://a.com", "https://a.com"),
        ("example.com/x", "https://example.com/x"),
        ("example.com:8080/x", "https://example.com:8080/x"),
        ("//example.com/x", "https://example.com/x"),
        ("example.com/a?u=http://b.com", "https://example.com/a?u=http://b.com"),
        ("http://8.8.8.8/", "http://8.8.8.8/"),
    ],
)
async def test_extract_normalizes_url(url, sent):
    client, rec = make_client(json_response({"objects": [{"content": "c"}]}))
    await run(extract_tool(client), url=url)
    assert rec.last.url.params["url"] == sent


def test_results_are_labelled_untrusted():
    for tool in DiffbotTools(api_token="x").tools(include_dql=True):
        assert tool.additional_properties == {"source_integrity": "untrusted"}

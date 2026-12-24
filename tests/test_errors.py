import httpx
import pytest
from agent_framework.exceptions import ToolExecutionException

from agent_framework_diffbot import DiffbotTools, ask_tool, web_search_tool
from agent_framework_diffbot._tools import extract_tool, organization_search_tool
from tests.conftest import TOKEN, json_response, make_client, run, sse


async def test_401():
    client, _ = make_client(json_response({"error": "nope"}, 401))
    with pytest.raises(ToolExecutionException) as ei:
        await run(web_search_tool(client), query="x")
    assert "DIFFBOT_API_TOKEN" in str(ei.value)
    assert TOKEN not in str(ei.value)


async def test_429():
    client, _ = make_client(json_response({}, 429, headers={"retry-after": "3"}))
    with pytest.raises(ToolExecutionException, match="rate limit"):
        await run(web_search_tool(client), query="x")


async def test_500_redacts():
    client, _ = make_client(json_response({"message": f"bad {TOKEN}"}, 500))
    with pytest.raises(ToolExecutionException) as ei:
        await run(web_search_tool(client), query="x")
    assert TOKEN not in str(ei.value)
    assert "***" in str(ei.value)


async def test_extraction_error():
    client, _ = make_client(json_response({"errorCode": 500, "error": "Could not download page"}))
    with pytest.raises(ToolExecutionException, match="could not extract"):
        await run(extract_tool(client), url="https://example.com")


async def test_transport_error_hides_url():
    def boom(request):
        raise httpx.ConnectError(f"failed https://api.diffbot.com/v3/analyze?token={TOKEN}")

    client, _ = make_client(boom)
    with pytest.raises(ToolExecutionException) as ei:
        await run(organization_search_tool(client), name="x")
    assert TOKEN not in str(ei.value)
    assert "diffbot.com/v3" not in str(ei.value)
    assert ei.value.__suppress_context__


async def test_timeout():
    def boom(request):
        raise httpx.ReadTimeout("slow")

    client, _ = make_client(boom)
    with pytest.raises(ToolExecutionException, match="timed out"):
        await run(web_search_tool(client), query="x")


@pytest.mark.parametrize(
    ("factory", "args", "body"),
    [
        (organization_search_tool, {"name": "x"}, {"error": f"bad {TOKEN}"}),
        (organization_search_tool, {"name": "x"}, {"hits": None}),
        (web_search_tool, {"query": "x"}, {}),
    ],
)
async def test_200_without_results_raises(factory, args, body):
    client, _ = make_client(json_response(body))
    with pytest.raises(ToolExecutionException, match="unexpected response") as ei:
        await run(factory(client), **args)
    assert TOKEN not in str(ei.value)


@pytest.mark.parametrize(
    ("factory", "args", "body"),
    [
        (organization_search_tool, {"name": "x"}, {"hits": 0, "data": []}),
        (organization_search_tool, {"name": "x"}, {"hits": 0}),
        (web_search_tool, {"query": "x"}, {"search_results": []}),
    ],
)
async def test_empty_results_do_not_raise(factory, args, body):
    client, _ = make_client(json_response(body))
    assert (await run(factory(client), **args))["results"] == []


@pytest.mark.parametrize(
    "stream", [sse(), 'data: {"error": "overloaded"}\n\ndata: [DONE]\n\n'], ids=["empty", "error-event"]
)
async def test_empty_ask_stream_raises(stream):
    client, _ = make_client(lambda r: httpx.Response(200, text=stream))
    with pytest.raises(ToolExecutionException, match="empty answer"):
        await run(ask_tool(client), question="q")


async def test_extract_without_body_has_note():
    client, _ = make_client(json_response({"objects": [{"title": "T"}]}))
    out = await run(extract_tool(client), url="https://e.com")
    assert out["content"] == "" and out["note"] == "No content extracted."


@pytest.mark.parametrize(
    ("factory", "args", "text"),
    [
        (web_search_tool, {"query": "x"}, f"<html>{TOKEN}</html>"),
        (web_search_tool, {"query": "x"}, "null"),
        (web_search_tool, {"query": "x"}, '{"search_results": ["oops"]}'),
        (organization_search_tool, {"name": "x"}, "[1]"),
        (extract_tool, {"url": "https://e.com"}, "null"),
        (extract_tool, {"url": "https://e.com"}, '{"objects": {"a": 1}}'),
    ],
)
async def test_unreadable_200_body(factory, args, text):
    client, _ = make_client(lambda r: httpx.Response(200, text=text))
    with pytest.raises(ToolExecutionException, match="unexpected response") as ei:
        await run(factory(client), **args)
    assert TOKEN not in str(ei.value)


async def test_closed_client():
    client, _ = make_client(json_response({}))
    await client.close()
    with pytest.raises(ToolExecutionException, match="closed"):
        await run(web_search_tool(client), query="x")


def _timing_out(diffbot: DiffbotTools) -> list[httpx.Request]:
    """Swap the owned client's transport, keeping its own timeout and retry settings."""
    requests: list[httpx.Request] = []

    def boom(request):
        requests.append(request)
        raise httpx.ReadTimeout("slow")

    diffbot.client._http._transport = httpx.MockTransport(boom)
    diffbot.client._http._mounts = {}  # ignore any proxy settings from the environment
    return requests


@pytest.mark.parametrize(
    ("name", "args"), [("diffbot_web_search", {"query": "x"}), ("diffbot_extract", {"url": "https://e.com"})]
)
async def test_timeout_is_retried_once(name, args):
    async with DiffbotTools(api_token=TOKEN) as diffbot:
        requests = _timing_out(diffbot)
        tool = next(t for t in diffbot.tools() if t.name == name)
        with pytest.raises(ToolExecutionException, match="timed out"):
            await run(tool, **args)
    assert len(requests) == 2
    assert requests[-1].extensions["timeout"]["read"] == 60


@pytest.mark.parametrize(("client_timeout", "read"), [(None, 60), (5, 40)])
async def test_extract_waits_longer_than_diffbot(client_timeout, read):
    async with DiffbotTools(api_token=TOKEN, timeout=client_timeout) as diffbot:
        requests = _timing_out(diffbot)
        with pytest.raises(ToolExecutionException):
            await run(diffbot.tools()[1], url="https://e.com")
    assert requests[-1].url.params["timeout"] == "30000"
    assert requests[-1].extensions["timeout"]["read"] == read

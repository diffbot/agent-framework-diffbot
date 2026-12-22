import httpx
import pytest
from agent_framework.exceptions import ToolExecutionException

from agent_framework_diffbot import web_search_tool
from agent_framework_diffbot._tools import extract_tool, organization_search_tool
from tests.conftest import TOKEN, json_response, make_client, run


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

import logging

import httpx

from agent_framework_diffbot import DiffbotTools
from agent_framework_diffbot._logging import _TokenRedactingFilter, install_httpx_token_filter
from tests.conftest import TOKEN, json_response, make_client, run


async def test_httpx_log_redacts_token(caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    client, rec = make_client(
        json_response({"objects": [{"title": "T", "content": "c", "pageUrl": "https://e.com/"}]})
    )
    tools = {t.name: t for t in DiffbotTools(client=client).tools()}
    await run(tools["diffbot_extract"], url="https://e.com")
    assert TOKEN in str(rec.last.url)  # the SDK really did send the token in the query string
    logs = "\n".join(r.getMessage() for r in caplog.records if r.name == "httpx")
    assert "HTTP Request" in logs
    assert TOKEN not in logs
    assert "token=***" in logs
    await client.close()


def test_filter_installed_once():
    DiffbotTools(api_token="a")
    DiffbotTools(api_token="b")
    install_httpx_token_filter()
    filters = logging.getLogger("httpx").filters
    assert sum(isinstance(f, _TokenRedactingFilter) for f in filters) == 1


def test_filter_redacts_and_leaves_other_params():
    url = httpx.URL("https://x/v3/analyze?url=a&token=SEC&mode=llm")
    rec = logging.LogRecord("httpx", logging.INFO, __file__, 1, "GET %s", (url,), None)
    assert _TokenRedactingFilter().filter(rec) is True
    assert rec.getMessage() == "GET https://x/v3/analyze?url=a&token=***&mode=llm"

import json
from pathlib import Path

import pytest
from agent_framework import FunctionTool
from agent_framework.exceptions import SettingNotFoundError

from agent_framework_diffbot import (
    DEFAULT_TOOL_NAMES,
    DiffbotTools,
    ask_tool,
    dql_tool,
    extract_tool,
    news_search_tool,
    organization_search_tool,
    person_search_tool,
    web_search_tool,
)
from tests.conftest import TOKEN, json_response, make_client


def test_explicit_token():
    assert DiffbotTools(api_token="explicit").client.token == "explicit"


def test_env_token(monkeypatch):
    monkeypatch.setenv("DIFFBOT_API_TOKEN", "fromenv")
    assert DiffbotTools().client.token == "fromenv"
    assert DiffbotTools(api_token="explicit").client.token == "explicit"


def test_env_file(tmp_path):
    f = tmp_path / ".env"
    f.write_text("DIFFBOT_API_TOKEN=fromfile\n")
    assert DiffbotTools(env_file_path=str(f)).client.token == "fromfile"
    with pytest.raises(FileNotFoundError):
        DiffbotTools(env_file_path=str(tmp_path / "missing.env"))


def test_missing_token_no_credentials_fallback(tmp_path):
    d = tmp_path / ".diffbot"
    d.mkdir()
    (d / "credentials").write_text("token=filetoken\n")
    with pytest.raises(SettingNotFoundError, match="DIFFBOT_API_TOKEN"):
        DiffbotTools()


@pytest.mark.parametrize("val", ["", "   "])
def test_empty_env(monkeypatch, val):
    monkeypatch.setenv("DIFFBOT_API_TOKEN", val)
    with pytest.raises(SettingNotFoundError):
        DiffbotTools()


async def test_injected_client_and_validation():
    client, _ = make_client(json_response({}))
    t = DiffbotTools(client=client)
    assert t.client is client
    with pytest.raises(ValueError):
        DiffbotTools(client=client, api_token="x")
    with pytest.raises(ValueError):
        DiffbotTools(client=client, timeout=3)
    for bad in (0, 51):
        with pytest.raises(ValueError):
            DiffbotTools(api_token="x", max_results=bad)
    with pytest.raises(ValueError):
        DiffbotTools(api_token="x", max_content_chars=10)
    await client.close()


def test_tools_list():
    t = DiffbotTools(api_token="x")
    tools = t.tools()
    assert all(isinstance(x, FunctionTool) for x in tools)
    assert tuple(x.name for x in tools) == DEFAULT_TOOL_NAMES
    assert len(tools) == 6
    with_dql = t.tools(include_dql=True)
    assert len(with_dql) == 7
    assert with_dql[-1].name == "diffbot_dql"
    names = [x.name for x in with_dql]
    assert len(set(names)) == len(names)
    for x in with_dql:
        assert x.approval_mode == "never_require"
        assert x.description
        assert x.name.startswith("diffbot_")
        blob = json.dumps(x.parameters())
        assert "token" not in blob


def test_repr_hides_token():
    assert TOKEN not in repr(DiffbotTools(api_token=TOKEN))


async def test_context_manager_closes_owned_only():
    async with DiffbotTools(api_token="x") as t:
        owned = t.client
    assert owned._http.is_closed
    client, _ = make_client(json_response({}))
    async with DiffbotTools(client=client):
        pass
    assert not client._http.is_closed
    await client.close()


def test_no_forbidden_credential_sources():
    src = Path(__file__).parent.parent / "src"
    text = "".join(p.read_text() for p in src.rglob("*.py"))
    assert "resolve_token" not in text
    assert ".diffbot/credentials" not in text


_SEARCHES = [web_search_tool, organization_search_tool, person_search_tool, news_search_tool, dql_tool]


@pytest.mark.parametrize("factory", _SEARCHES)
@pytest.mark.parametrize("bad", [-1, 0, 51])
def test_factories_check_max_results(factory, bad):
    client, _ = make_client(json_response({}))
    with pytest.raises(ValueError, match="max_results"):
        factory(client, max_results=bad)


@pytest.mark.parametrize("factory", [*_SEARCHES, extract_tool, ask_tool])
def test_factories_check_max_content_chars(factory):
    client, _ = make_client(json_response({}))
    with pytest.raises(ValueError, match="max_content_chars"):
        factory(client, max_content_chars=999)

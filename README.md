# agent-framework-diffbot

[Diffbot](https://www.diffbot.com) tools for [Microsoft Agent Framework](https://github.com/microsoft/agent-framework):
live web search, page extraction (Markdown), Knowledge Graph search for organizations, people and news, and
Diffbot's grounded LLM, as plain `FunctionTool`s.

## Install

```bash
pip install agent-framework-diffbot
```

Requires Python 3.11+. The package is not yet published to PyPI; until then install from git:
`pip install git+https://github.com/diffbot/agent-framework-diffbot`.

## Authentication

The token is resolved, in order, with Agent Framework's `load_settings`:

1. the explicit `api_token=` argument,
2. a `.env` file you pass as `env_file_path=` (it must exist, otherwise `FileNotFoundError`),
3. the `DIFFBOT_API_TOKEN` environment variable.

If none is found, `DiffbotTools()` raises `SettingNotFoundError` before any agent run. The package never reads other
credential files. The token is never a tool argument, so the model never sees it.

For Azure Key Vault or any other secret store, read the secret yourself and pass it in:

```python
from azure.keyvault.secrets import SecretClient

token = SecretClient(vault_url, credential).get_secret("diffbot-api-token").value
diffbot = DiffbotTools(api_token=token)
```

Get a token at [diffbot.com](https://www.diffbot.com).

> Note: the Diffbot SDK's HTTP client (`httpx`) logs request URLs at INFO level, and the Knowledge Graph and extract
> endpoints carry the token in the query string. Keep the `httpx` logger at WARNING in production.

## Quick start

```python
import asyncio

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient  # pip install agent-framework-openai

from agent_framework_diffbot import DiffbotTools


async def main() -> None:
    async with DiffbotTools() as diffbot:  # token from DIFFBOT_API_TOKEN
        agent = Agent(
            client=OpenAIChatClient(model="gpt-4.1"),
            instructions="Research assistant. Use the Diffbot tools.",
            tools=diffbot.tools(),
        )
        print(await agent.run("Who is the CEO of Diffbot, and what has the company announced lately?"))


asyncio.run(main())
```

Any function-calling chat client works (Foundry, Anthropic, Ollama, ...).

## Tools

| Tool | Purpose | Arguments |
| --- | --- | --- |
| `diffbot_web_search` | Live web search with page snippets | `query` |
| `diffbot_extract` | Page content as Markdown or structured object | `url`, `page_type` |
| `diffbot_search_organizations` | Companies from the Knowledge Graph | `name`, `homepage`, `industry`, `city`, `country`, `min/max_employees`, `min/max_revenue_usd`, `is_public` |
| `diffbot_search_people` | People from the Knowledge Graph | `name`, `employer`, `title`, `city`, `country` |
| `diffbot_search_news` | News articles from the Knowledge Graph | `mentions`, `text`, `title`, `publisher`, `language`, `since`, `until` |
| `diffbot_ask` | Diffbot LLM with web/KG grounding | `question`, optional `json_schema` |
| `diffbot_dql` *(opt-in)* | Raw DQL | `query`, `offset` |

Results are compact JSON strings:

- **web search**: `results[]` of `title`, `url`, `date`, `content` (truncated).
- **extract**: for `page_type="analyze"` (default) `url`, `title`, `type`, `content` (Markdown), `truncated`; for other
  page types `url`, `type`, `object` (without `html`/`dom`/`links`).
- **organizations**: `name`, `diffbotUri`, `homepageUri`, `summary`, `description` (500 chars), `nbEmployees`, `revenue`,
  `isPublic`, `foundingDate`, `ceo`, `industries` (5), `city`, `country`, `linkedInUri`.
- **people**: `name`, `diffbotUri`, `summary`, `description`, `currentEmployments` (3), `city`, `country`,
  `linkedInUri`, `homepageUri`.
- **news**: `title`, `pageUrl`, `siteName`, `author`, `date`, `language`, `sentiment`, `tags` (5), `text` (1000 chars).
- **ask**: `{"answer": ...}` (text, or JSON when `json_schema` is given).

Search tools build escaped DQL; free text is quoted, and numbers, dates and language codes are validated before any
request. Industry and country are free text (the industry taxonomy is too large for an enum).

## Options

```python
DiffbotTools(
    api_token=None,  # explicit token
    env_file_path=None,  # .env file
    timeout=60.0,  # HTTP timeout (seconds)
    max_results=10,  # 1-50, per search
    max_content_chars=20_000,
    client=None,  # inject your own diffbot.DiffbotAsync (not closed by DiffbotTools)
)
```

## Picking a subset

```python
wanted = {"diffbot_web_search", "diffbot_extract"}
tools = [t for t in diffbot.tools() if t.name in wanted]
```

or use the standalone factories, e.g. `web_search_tool(client)`, `organization_search_tool(client)`.

## Raw DQL (opt-in)

`diffbot.tools(include_dql=True)` appends `diffbot_dql`. Models write poor DQL, so prefer the structured search tools.

## Approvals

All tools are read-only and use `approval_mode="never_require"`. To require human review, set `approval_mode` on the
returned tools or wrap them with Agent Framework's tool-approval middleware.

## Errors

Tools raise `ToolExecutionException` with short, token-free messages. Agent Framework shows the model
`"Error: Function failed."` unless `include_detailed_errors=True`.

## Already using MCP?

Agent Framework can call Diffbot's hosted MCP server (`https://mcp.diffbot.com/mcp`) with `MCPStreamableHTTPTool`, no
package needed. Prefer this package for typed, validated, in-process tools with no MCP hop. The MCP server exposes a
different tool set.

## Not in v0.1

Enhance, crawl, bulk jobs, and .NET.

## Development

```bash
uv sync --extra dev
uv run pytest
DIFFBOT_API_TOKEN=... uv run pytest -m live   # live API tests
```

## License

MIT

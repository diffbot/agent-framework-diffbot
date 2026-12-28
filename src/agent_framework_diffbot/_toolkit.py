"""``DiffbotTools``: owns one ``DiffbotAsync`` client and returns FunctionTools."""

from __future__ import annotations

import logging
from types import TracebackType
from typing import TypedDict

from agent_framework import FunctionTool, SecretString, load_settings
from agent_framework.exceptions import SettingNotFoundError
from diffbot import DiffbotAsync, RetryPolicy

from ._logging import install_httpx_token_filter
from ._tools import (
    DEFAULT_MAX_CONTENT_CHARS,
    DEFAULT_MAX_RESULTS,
    _check_limits,
    ask_tool,
    dql_tool,
    extract_tool,
    news_search_tool,
    organization_search_tool,
    person_search_tool,
    web_search_tool,
)

logger = logging.getLogger("agent_framework_diffbot")

DEFAULT_TIMEOUT = 60.0  # seconds; longer than Diffbot's own 30s page fetch
MAX_ATTEMPTS = 2  # the first try plus one retry

_NO_TOKEN = (
    "No Diffbot API token found. Pass api_token=... or set the DIFFBOT_API_TOKEN environment variable "
    "(or put it in the .env file given as env_file_path)."
)


class DiffbotSettings(TypedDict, total=False):
    """Settings resolved by ``load_settings`` with prefix ``DIFFBOT_`` (``DIFFBOT_API_TOKEN``)."""

    api_token: SecretString | None


class DiffbotTools:
    def __init__(
        self,
        api_token: str | None = None,
        *,
        client: DiffbotAsync | None = None,
        env_file_path: str | None = None,
        env_file_encoding: str | None = None,
        timeout: float | None = None,
        max_results: int = DEFAULT_MAX_RESULTS,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    ) -> None:
        _check_limits(max_results=max_results, max_content_chars=max_content_chars)
        if client is not None and api_token is not None:
            raise ValueError("Pass either api_token or client, not both.")
        if client is not None and timeout is not None:
            raise ValueError("Configure timeout on the injected client instead.")
        self._max_results = max_results
        self._max_content_chars = max_content_chars
        install_httpx_token_filter()

        if client is not None:
            self._client = client
            self._owns_client = False
            return

        try:
            settings = load_settings(
                DiffbotSettings,
                env_prefix="DIFFBOT_",
                env_file_path=env_file_path,
                env_file_encoding=env_file_encoding,
                required_fields=["api_token"],
                api_token=api_token,
            )
        except SettingNotFoundError:
            raise SettingNotFoundError(_NO_TOKEN) from None
        secret = settings.get("api_token")
        token = secret.get_secret_value() if isinstance(secret, SecretString) else secret
        if not token or not token.strip():
            raise SettingNotFoundError(_NO_TOKEN)
        self._client = DiffbotAsync(
            token.strip(),
            timeout=DEFAULT_TIMEOUT if timeout is None else timeout,
            retry=RetryPolicy(max_attempts=MAX_ATTEMPTS),
        )
        self._owns_client = True

    @property
    def client(self) -> DiffbotAsync:
        return self._client

    def tools(self, *, include_dql: bool = False) -> list[FunctionTool]:
        c, n, m = self._client, self._max_results, self._max_content_chars
        out = [
            web_search_tool(c, max_results=n, max_content_chars=m),
            extract_tool(c, max_content_chars=m),
            organization_search_tool(c, max_results=n, max_content_chars=m),
            person_search_tool(c, max_results=n, max_content_chars=m),
            news_search_tool(c, max_results=n, max_content_chars=m),
            ask_tool(c, max_content_chars=m),
        ]
        if include_dql:
            out.append(dql_tool(c, max_results=n, max_content_chars=m))
        return out

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> DiffbotTools:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.close()

    def __repr__(self) -> str:
        return f"DiffbotTools(max_results={self._max_results}, owns_client={self._owns_client})"

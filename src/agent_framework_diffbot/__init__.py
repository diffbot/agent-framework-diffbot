"""Diffbot tools for Microsoft Agent Framework."""

from importlib.metadata import PackageNotFoundError, version

from ._toolkit import DiffbotSettings, DiffbotTools
from ._tools import (
    AskInput,
    DqlInput,
    ExtractInput,
    NewsSearchInput,
    OrganizationSearchInput,
    PersonSearchInput,
    WebSearchInput,
    ask_tool,
    dql_tool,
    extract_tool,
    news_search_tool,
    organization_search_tool,
    person_search_tool,
    web_search_tool,
)

try:
    __version__ = version("agent-framework-diffbot")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

DEFAULT_TOOL_NAMES = (
    "diffbot_web_search",
    "diffbot_extract",
    "diffbot_search_organizations",
    "diffbot_search_people",
    "diffbot_search_news",
    "diffbot_ask",
)

__all__ = [
    "DEFAULT_TOOL_NAMES",
    "AskInput",
    "DiffbotSettings",
    "DiffbotTools",
    "DqlInput",
    "ExtractInput",
    "NewsSearchInput",
    "OrganizationSearchInput",
    "PersonSearchInput",
    "WebSearchInput",
    "__version__",
    "ask_tool",
    "dql_tool",
    "extract_tool",
    "news_search_tool",
    "organization_search_tool",
    "person_search_tool",
    "web_search_tool",
]

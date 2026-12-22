"""Input models, async tool functions, factories and result shaping."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from typing import Annotated, Any, Literal

from agent_framework import FunctionTool
from agent_framework.exceptions import ToolExecutionException
from diffbot import DiffbotAsync
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import _dql
from ._errors import diffbot_errors
from ._logging import install_httpx_token_filter

logger = logging.getLogger("agent_framework_diffbot")

DEFAULT_MAX_RESULTS = 10
MAX_RESULTS_CAP = 50
DEFAULT_MAX_CONTENT_CHARS = 20_000

ExtractPageType = Literal["analyze", "article", "product", "discussion", "job", "image", "video", "list", "event"]

WEB_SEARCH_DESCRIPTION = (
    "Search the live web with Diffbot and return ranked results with page text snippets. "
    "Use for current events or anything needing up-to-date web sources."
)
EXTRACT_DESCRIPTION = (
    "Fetch a URL and return its main content as clean Markdown (page_type='analyze'), or as a structured "
    "object for article/product/discussion/job/image/video/list/event pages."
)
ORG_DESCRIPTION = (
    "Find companies and organizations in the Diffbot Knowledge Graph by name, website, industry, location, "
    "employee count, revenue (USD), or public/private status. Returns firmographic facts."
)
PERSON_DESCRIPTION = "Find people in the Diffbot Knowledge Graph by name, current employer, job title, or location."
NEWS_DESCRIPTION = (
    "Find news articles in the Diffbot Knowledge Graph that mention an entity, contain text, match a title or "
    "publisher, in a language (ISO 639-1 code), within a date range (YYYY-MM-DD). Newest first."
)
DQL_DESCRIPTION = (
    "Expert tool: run a raw Diffbot Query Language (DQL) query against the Knowledge Graph. The query must be "
    'valid DQL (e.g. `type:Organization name:"Diffbot"`). Prefer the structured search tools.'
)
ASK_DESCRIPTION = (
    "Ask Diffbot's LLM, which answers with web and Knowledge Graph grounding and citations. "
    "Optionally pass a JSON Schema to get structured JSON back."
)


# --------------------------------------------------------------------------- input models


def _check_quotable(v: str | None) -> str | None:
    if v is not None:
        _dql.quote(v)
    return v


Text = Annotated[str, Field(min_length=1, max_length=200)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WebSearchInput(_Base):
    query: Annotated[str, Field(min_length=1, max_length=500, description="Natural-language web search query.")]


class ExtractInput(_Base):
    url: Annotated[str, Field(min_length=1, max_length=2048, description="http(s) URL of the page to fetch.")]
    page_type: ExtractPageType = Field(
        "analyze",
        description="'analyze' returns Markdown of the main content; other values return a structured object.",
    )

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        v = v.strip()
        if not v or re.search(r"[\s\x00-\x1f\x7f]", v):
            raise ValueError("url must not contain whitespace or control characters")
        if "://" in v:
            if v.split("://", 1)[0].lower() not in ("http", "https"):
                raise ValueError("only http and https URLs are supported")
        elif re.match(r"^(file|javascript|data|ftp|mailto|about|blob|vbscript):", v, re.I):
            raise ValueError("only http and https URLs are supported")
        return v


class OrganizationSearchInput(_Base):
    name: Text | None = Field(None, description="Organization name.")
    homepage: Text | None = Field(None, description="Website domain or URL, e.g. 'diffbot.com'.")
    industry: Text | None = Field(None, description="Industry/category name, e.g. 'Software Companies'.")
    city: Text | None = Field(None, description="Headquarters city.")
    country: Text | None = Field(None, description="Headquarters country, e.g. 'Germany'.")
    min_employees: int | None = Field(None, ge=0, le=10_000_000, description="Minimum employee count.")
    max_employees: int | None = Field(None, ge=0, le=10_000_000, description="Maximum employee count.")
    min_revenue_usd: float | None = Field(None, ge=0, description="Minimum annual revenue in USD.")
    max_revenue_usd: float | None = Field(None, ge=0, description="Maximum annual revenue in USD.")
    is_public: bool | None = Field(None, description="True for publicly traded companies, false for private.")

    @field_validator("name", "homepage", "industry", "city", "country")
    @classmethod
    def _q(cls, v: str | None) -> str | None:
        return _check_quotable(v)

    @model_validator(mode="after")
    def _check(self) -> OrganizationSearchInput:
        _dql.build_organization_query(**self.to_kwargs())
        return self

    def to_kwargs(self) -> dict[str, Any]:
        d = self.model_dump()
        d["min_revenue"] = d.pop("min_revenue_usd")
        d["max_revenue"] = d.pop("max_revenue_usd")
        return d


class PersonSearchInput(_Base):
    name: Text | None = Field(None, description="Person's name.")
    employer: Text | None = Field(None, description="Current employer name.")
    title: Text | None = Field(None, description="Current job title, e.g. 'CEO'.")
    city: Text | None = Field(None, description="City of residence.")
    country: Text | None = Field(None, description="Country of residence.")

    @field_validator("name", "employer", "title", "city", "country")
    @classmethod
    def _q(cls, v: str | None) -> str | None:
        return _check_quotable(v)

    @model_validator(mode="after")
    def _check(self) -> PersonSearchInput:
        _dql.build_person_query(**self.model_dump())
        return self


class NewsSearchInput(_Base):
    mentions: Text | None = Field(None, description="Entity (company, person, topic) the article mentions.")
    text: Text | None = Field(None, description="Words or phrase the article text contains.")
    title: Text | None = Field(None, description="Words or phrase in the article title.")
    publisher: Text | None = Field(None, description="Publisher/site name, e.g. 'Reuters'.")
    language: Annotated[str, Field(pattern="^[a-z]{2}$")] | None = Field(
        None, description="Two-letter ISO 639-1 language code, e.g. 'en'."
    )
    since: dt.date | None = Field(None, description="Earliest publication date (YYYY-MM-DD).")
    until: dt.date | None = Field(None, description="Latest publication date (YYYY-MM-DD).")

    @field_validator("mentions", "text", "title", "publisher")
    @classmethod
    def _q(cls, v: str | None) -> str | None:
        return _check_quotable(v)

    @model_validator(mode="after")
    def _check(self) -> NewsSearchInput:
        _dql.build_article_query(**self.model_dump())
        return self


class DqlInput(_Base):
    query: Annotated[str, Field(min_length=1, max_length=4000, description="A valid DQL query.")]
    offset: int = Field(0, ge=0, le=1000, description="Number of results to skip (paging).")

    @field_validator("query")
    @classmethod
    def _nul(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("query must not contain NUL characters")
        return v


class AskInput(_Base):
    question: Annotated[str, Field(min_length=1, max_length=4000, description="Question for Diffbot's LLM.")]
    json_schema: dict[str, Any] | None = Field(
        None, description="Optional JSON Schema; when given, the answer is returned as JSON matching it."
    )


# --------------------------------------------------------------------------- shaping


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _get(d: Any, path: str) -> Any:
    cur = d
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


def _cut(v: Any, n: int) -> Any:
    return v[:n] if isinstance(v, str) else v


def _shape_org(e: dict[str, Any]) -> dict[str, Any]:
    cats = e.get("categories") or []
    return _clean(
        {
            "name": e.get("name"),
            "diffbotUri": e.get("diffbotUri"),
            "homepageUri": e.get("homepageUri"),
            "summary": e.get("summary"),
            "description": _cut(e.get("description"), 500),
            "nbEmployees": e.get("nbEmployees"),
            "revenue": _clean({"value": _get(e, "revenue.value"), "currency": _get(e, "revenue.currency")}),
            "isPublic": e.get("isPublic"),
            "foundingDate": _get(e, "foundingDate.str"),
            "ceo": _get(e, "ceo.name"),
            "industries": [c.get("name") for c in cats[:5] if isinstance(c, dict) and c.get("name")],
            "city": _get(e, "location.city.name"),
            "country": _get(e, "location.country.name"),
            "linkedInUri": e.get("linkedInUri"),
        }
    )


def _shape_person(e: dict[str, Any]) -> dict[str, Any]:
    emps = [x for x in (e.get("employments") or []) if isinstance(x, dict)]
    current = [x for x in emps if x.get("isCurrent")] or emps
    return _clean(
        {
            "name": e.get("name"),
            "diffbotUri": e.get("diffbotUri"),
            "summary": e.get("summary"),
            "description": _cut(e.get("description"), 500),
            "currentEmployments": [
                _clean({"employer": _get(x, "employer.name"), "title": x.get("title")}) for x in current[:3]
            ],
            "city": _get(e, "location.city.name"),
            "country": _get(e, "location.country.name"),
            "linkedInUri": e.get("linkedInUri"),
            "homepageUri": e.get("homepageUri"),
        }
    )


def _shape_article(e: dict[str, Any]) -> dict[str, Any]:
    tags = e.get("tags") or []
    return _clean(
        {
            "title": e.get("title"),
            "pageUrl": e.get("pageUrl"),
            "siteName": e.get("siteName"),
            "author": e.get("author"),
            "date": _get(e, "date.str"),
            "language": e.get("language"),
            "sentiment": e.get("sentiment"),
            "tags": [t.get("label") for t in tags[:5] if isinstance(t, dict) and t.get("label")],
            "text": _cut(e.get("text"), 1000),
        }
    )


def _shape_generic(e: dict[str, Any]) -> dict[str, Any]:
    return _clean({k: _cut(e.get(k), 500) for k in ("type", "name", "title", "diffbotUri", "summary")})


def _shape_web_result(r: Any, max_chars: int) -> dict[str, Any]:
    return _clean(
        {
            "title": r.get("title"),
            "url": r.get("pageUrl"),
            "date": r.get("date"),
            "content": _cut(r.get("content"), max_chars),
        }
    )


def _shape_entity(e: dict[str, Any]) -> dict[str, Any]:
    t = e.get("type")
    if t == "Organization":
        return _shape_org(e)
    if t == "Person":
        return _shape_person(e)
    if t == "Article":
        return _shape_article(e)
    return _shape_generic(e)


def _entities(resp: Any) -> list[dict[str, Any]]:
    out = []
    for hit in (resp or {}).get("data") or []:
        ent = hit.get("entity") if isinstance(hit, dict) else None
        if isinstance(ent, dict):
            out.append(ent)
    return out


def _tool(name: str, description: str, func: Any, model: type[BaseModel]) -> FunctionTool:
    install_httpx_token_filter()  # standalone factories may be used without DiffbotTools
    return FunctionTool(name=name, description=description, func=func, input_model=model, approval_mode="never_require")


def _build(builder: Any, **kwargs: Any) -> str:
    try:
        return builder(**kwargs)
    except ValueError as e:  # unreachable after model validation; defensive
        raise ToolExecutionException(str(e)) from None


# --------------------------------------------------------------------------- factories


def web_search_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    async def diffbot_web_search(query: str) -> str:
        logger.debug("diffbot_web_search")
        async with diffbot_errors(client.token):
            resp = await client.web_search(query, num_results=max_results)
        per = max_content_chars // max(1, max_results)
        results = [_shape_web_result(r, per) for r in (resp or {}).get("search_results") or []]
        return _dumps({"query": query, "results": results})

    return _tool("diffbot_web_search", WEB_SEARCH_DESCRIPTION, diffbot_web_search, WebSearchInput)


def extract_tool(client: DiffbotAsync, *, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS) -> FunctionTool:
    async def diffbot_extract(url: str, page_type: str = "analyze") -> str:
        logger.debug("diffbot_extract")
        async with diffbot_errors(client.token):
            if page_type == "analyze":
                resp: Any = await client.extract(url, api="analyze", fmt="markdown")
            else:
                resp = await client.extract(url, api=page_type, fmt="json")
        objs = (resp or {}).get("objects") or []
        if not objs:
            return _dumps({"url": url, "content": "", "note": "No content extracted."})
        obj = objs[0]
        if page_type == "analyze":
            content = obj.get("content") or obj.get("text") or ""
            return _dumps(
                {
                    "url": obj.get("pageUrl") or url,
                    "title": obj.get("title"),
                    "type": obj.get("type"),
                    "content": content[:max_content_chars],
                    "truncated": len(content) > max_content_chars,
                }
            )
        trimmed = {k: _cut(v, max_content_chars) for k, v in obj.items() if k not in ("html", "dom", "links")}
        return _dumps({"url": obj.get("pageUrl") or url, "type": page_type, "object": trimmed})

    return _tool("diffbot_extract", EXTRACT_DESCRIPTION, diffbot_extract, ExtractInput)


def organization_search_tool(client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS) -> FunctionTool:
    async def diffbot_search_organizations(
        name: str | None = None,
        homepage: str | None = None,
        industry: str | None = None,
        city: str | None = None,
        country: str | None = None,
        min_employees: int | None = None,
        max_employees: int | None = None,
        min_revenue_usd: float | None = None,
        max_revenue_usd: float | None = None,
        is_public: bool | None = None,
    ) -> str:
        query = _build(
            _dql.build_organization_query,
            name=name,
            homepage=homepage,
            industry=industry,
            city=city,
            country=country,
            min_employees=min_employees,
            max_employees=max_employees,
            min_revenue=min_revenue_usd,
            max_revenue=max_revenue_usd,
            is_public=is_public,
        )
        logger.debug("diffbot_search_organizations query=%s", query)
        async with diffbot_errors(client.token):
            resp = await client.dql(query, size=max_results)
        return _dumps(
            {"query": query, "hits": (resp or {}).get("hits"), "results": [_shape_org(e) for e in _entities(resp)]}
        )

    return _tool("diffbot_search_organizations", ORG_DESCRIPTION, diffbot_search_organizations, OrganizationSearchInput)


def person_search_tool(client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS) -> FunctionTool:
    async def diffbot_search_people(
        name: str | None = None,
        employer: str | None = None,
        title: str | None = None,
        city: str | None = None,
        country: str | None = None,
    ) -> str:
        query = _build(_dql.build_person_query, name=name, employer=employer, title=title, city=city, country=country)
        logger.debug("diffbot_search_people query=%s", query)
        async with diffbot_errors(client.token):
            resp = await client.dql(query, size=max_results)
        return _dumps(
            {"query": query, "hits": (resp or {}).get("hits"), "results": [_shape_person(e) for e in _entities(resp)]}
        )

    return _tool("diffbot_search_people", PERSON_DESCRIPTION, diffbot_search_people, PersonSearchInput)


def news_search_tool(client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS) -> FunctionTool:
    async def diffbot_search_news(
        mentions: str | None = None,
        text: str | None = None,
        title: str | None = None,
        publisher: str | None = None,
        language: str | None = None,
        since: dt.date | None = None,
        until: dt.date | None = None,
    ) -> str:
        query = _build(
            _dql.build_article_query,
            mentions=mentions,
            text=text,
            title=title,
            publisher=publisher,
            language=language,
            since=since,
            until=until,
        )
        logger.debug("diffbot_search_news query=%s", query)
        async with diffbot_errors(client.token):
            resp = await client.dql(query, size=max_results)
        return _dumps(
            {"query": query, "hits": (resp or {}).get("hits"), "results": [_shape_article(e) for e in _entities(resp)]}
        )

    return _tool("diffbot_search_news", NEWS_DESCRIPTION, diffbot_search_news, NewsSearchInput)


def dql_tool(client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS) -> FunctionTool:
    async def diffbot_dql(query: str, offset: int = 0) -> str:
        logger.debug("diffbot_dql query=%s", query)
        async with diffbot_errors(client.token):
            resp = await client.dql(query, size=max_results, from_=offset)
        return _dumps(
            {"query": query, "hits": (resp or {}).get("hits"), "results": [_shape_entity(e) for e in _entities(resp)]}
        )

    return _tool("diffbot_dql", DQL_DESCRIPTION, diffbot_dql, DqlInput)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def ask_tool(client: DiffbotAsync, *, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS) -> FunctionTool:
    async def diffbot_ask(question: str, json_schema: dict[str, Any] | None = None) -> str:
        logger.debug("diffbot_ask")
        messages: Any = [{"role": "user", "content": question}]
        async with diffbot_errors(client.token):
            if json_schema is not None:
                answer: Any = await client.ask_json(messages, schema=json_schema)
                return _dumps({"answer": answer})
            text = "".join([c async for c in client.ask(messages)])
        text = _THINK.sub("", text).strip()
        return _dumps({"answer": text[:max_content_chars]})

    return _tool("diffbot_ask", ASK_DESCRIPTION, diffbot_ask, AskInput)

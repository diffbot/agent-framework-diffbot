"""Input models, async tool functions, factories and result shaping."""

from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import re
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from agent_framework import FunctionTool
from agent_framework.exceptions import ToolExecutionException
from diffbot import DiffbotAsync
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from . import _dql
from ._errors import diffbot_errors, redact
from ._limits import cut_json, dumps, fit, fit_records, strip_markup
from ._logging import install_httpx_token_filter

logger = logging.getLogger("agent_framework_diffbot")

DEFAULT_MAX_RESULTS = 10
MAX_RESULTS_CAP = 50
DEFAULT_MAX_CONTENT_CHARS = 20_000
MIN_CONTENT_CHARS = 1000
EXTRACT_TIMEOUT_MS = 30_000  # server-side page fetch; the SDK makes the HTTP client wait 10s longer
ARCHIVE_AFTER_DAYS = 150  # Diffbot's default article index covers about the last 6 months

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
    "publisher, in a language (ISO 639-1 code), within a date range (YYYY-MM-DD). Newest first. "
    "Without since or until, usually only about the last 6 months are searched; pass dates to find older articles."
)
DQL_DESCRIPTION = (
    "Expert tool: run a raw Diffbot Query Language (DQL) query against the Knowledge Graph. The query must be "
    'valid DQL (e.g. `type:Organization name:"Diffbot"`). Prefer the structured search tools.'
)
ASK_DESCRIPTION = (
    "Ask Diffbot's LLM, which answers with web and Knowledge Graph grounding and citations. "
    "Optionally pass a JSON Schema to get structured JSON back."
)


# --------------------------------------------------------------------------- limits and URL checks


def _check_limits(*, max_results: int | None = None, max_content_chars: int | None = None) -> None:
    """Validate the limits shared by ``DiffbotTools`` and the standalone factories."""
    if max_results is not None and not 1 <= max_results <= MAX_RESULTS_CAP:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_CAP}")
    if max_content_chars is not None and max_content_chars < MIN_CONTENT_CHARS:
        raise ValueError(f"max_content_chars must be at least {MIN_CONTENT_CHARS}")


def _check_host(host: str) -> None:
    """Reject local and non-global hosts without any DNS lookup (Diffbot does the fetching)."""
    host = host.rstrip(".")
    if not host or "%" in host or host == "localhost" or host.endswith(".localhost"):
        raise ValueError("url must point to a public host")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Shorthand IPv4 forms such as 127.1, 2130706433 or 0x7f000001.
        if re.fullmatch(r"0x[0-9a-f]*|[0-9]+", host.rsplit(".", 1)[-1]):
            raise ValueError("url must point to a public host") from None
        return
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if not ip.is_global or ip.is_multicast:
        raise ValueError("url must point to a public host")


def _normalize_url(v: str) -> str:
    """Return an absolute http(s) URL with a lowercase scheme, adding ``https://`` when there is none."""
    v = v.strip()
    if not v or re.search(r"[\s\x00-\x1f\x7f]", v):
        raise ValueError("url must not contain whitespace or control characters")
    scheme = re.match(r"([a-z][a-z0-9+.-]*):", v, re.I)
    # "example.com:8080/x" is a host and a port, not a scheme.
    if scheme and not re.match(r"[\w-]+(\.[\w-]+)+:[0-9]+([/?#]|$)", v):
        name = scheme.group(1).lower()
        if name not in ("http", "https") or not v[scheme.end() :].startswith("//"):
            raise ValueError("only http and https URLs are supported")
        v = name + v[scheme.end() - 1 :]
    else:
        v = ("https:" if v.startswith("//") else "https://") + v
    parts = urlsplit(v)  # raises ValueError for a malformed IPv6 host
    _ = parts.port  # raises ValueError for a malformed port
    if "@" in parts.netloc or "\\" in parts.netloc:
        raise ValueError("url must not contain credentials or backslashes")
    if not parts.hostname:
        raise ValueError("url must include a host")
    _check_host(parts.hostname)
    return v


# --------------------------------------------------------------------------- input models


def _check_quotable(v: str | None) -> str | None:
    if v is not None:
        _dql.quote(v)
    return v


Text = Annotated[str, Field(min_length=1, max_length=200)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _stripped(max_length: int) -> StringConstraints:
    return StringConstraints(strip_whitespace=True, min_length=1, max_length=max_length)


class WebSearchInput(_Base):
    query: Annotated[str, _stripped(500), Field(description="Natural-language web search query.")]


class ExtractInput(_Base):
    url: Annotated[str, Field(min_length=1, max_length=2048, description="http(s) URL of the page to fetch.")]
    page_type: ExtractPageType = Field(
        "analyze",
        description="'analyze' returns Markdown of the main content; other values return a structured object.",
    )

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        return _normalize_url(v)


class OrganizationSearchInput(_Base):
    name: Text | None = Field(None, description="Organization name.")
    homepage: Text | None = Field(None, description="Website domain or URL, e.g. 'diffbot.com'.")
    industry: Text | None = Field(None, description="Industry/category name, e.g. 'Software Companies'.")
    city: Text | None = Field(None, description="Headquarters city.")
    country: Text | None = Field(None, description="Headquarters country, e.g. 'Germany'.")
    min_employees: int | None = Field(None, ge=0, le=10_000_000, description="Minimum employee count.")
    max_employees: int | None = Field(None, ge=0, le=10_000_000, description="Maximum employee count.")
    min_revenue_usd: float | None = Field(
        None, ge=0, le=1e15, allow_inf_nan=False, description="Minimum annual revenue in USD."
    )
    max_revenue_usd: float | None = Field(
        None, ge=0, le=1e15, allow_inf_nan=False, description="Maximum annual revenue in USD."
    )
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
    question: Annotated[str, _stripped(4000), Field(description="Question for Diffbot's LLM.")]
    json_schema: dict[str, Any] | None = Field(
        None, description="Optional JSON Schema; when given, the answer is returned as JSON matching it."
    )


# --------------------------------------------------------------------------- shaping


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


def _date(v: Any) -> Any:
    """Diffbot dates look like ``d2026-12-01T10:00``; drop the leading ``d``."""
    return v[1:] if isinstance(v, str) and re.match(r"d\d", v) else v


def _shape_org(e: dict[str, Any]) -> dict[str, Any]:
    cats = e.get("categories") or []
    return _clean(
        {
            "name": e.get("name"),
            "diffbotUri": e.get("diffbotUri"),
            "homepageUri": e.get("homepageUri"),
            "summary": _cut(e.get("summary"), 500),
            "description": _cut(e.get("description"), 500),
            "nbEmployees": e.get("nbEmployees"),
            "revenue": _clean({"value": _get(e, "revenue.value"), "currency": _get(e, "revenue.currency")}),
            "isPublic": e.get("isPublic"),
            "foundingDate": _date(_get(e, "foundingDate.str")),
            "ceo": _get(e, "ceo.name"),
            "industries": [c.get("name") for c in cats[:5] if isinstance(c, dict) and c.get("name")],
            "city": _get(e, "location.city.name"),
            "country": _get(e, "location.country.name"),
            "linkedInUri": e.get("linkedInUri"),
        }
    )


def _shape_person(e: dict[str, Any], employer: str | None = None, title: str | None = None) -> dict[str, Any]:
    def misses(wanted: str | None, value: Any) -> bool:
        return bool(wanted) and str(wanted).strip().casefold() not in str(value or "").casefold()

    emps = [x for x in (e.get("employments") or []) if isinstance(x, dict)]
    # Jobs matching the searched employer and title come first (stable, so otherwise in Diffbot's order).
    emps.sort(key=lambda x: (misses(employer, _get(x, "employer.name")), misses(title, x.get("title"))))

    def jobs(current: bool) -> list[dict[str, Any]]:
        chosen = [x for x in emps if bool(x.get("isCurrent")) is current]
        return [_clean({"employer": _get(x, "employer.name"), "title": x.get("title")}) for x in chosen[:3]]

    return _clean(
        {
            "name": e.get("name"),
            "diffbotUri": e.get("diffbotUri"),
            "summary": _cut(e.get("summary"), 500),
            "description": _cut(e.get("description"), 500),
            "currentEmployments": jobs(True),
            "pastEmployments": jobs(False),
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
            "date": _date(_get(e, "date.str")),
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


def _rows(resp: Any, key: str, token: str) -> list[Any]:
    """The result list of a response. A missing list is a failure; an empty one is a valid answer."""
    rows = resp.get(key)
    if isinstance(rows, list):
        return rows
    if key == "data" and resp.get("hits") == 0:
        return []
    message = resp.get("message") or resp.get("error")
    detail = f": {redact(message, token)}" if isinstance(message, str) else ""
    raise ToolExecutionException(f"Diffbot returned an unexpected response (no results field){detail}")


def _entities(resp: Any, token: str) -> list[dict[str, Any]]:
    out = []
    for hit in _rows(resp, "data", token):
        ent = hit.get("entity") if isinstance(hit, dict) else None
        if isinstance(ent, dict):
            out.append(ent)
    return out


def _dql_records(resp: Any, token: str) -> list[dict[str, Any]]:
    """Entities, plus the ``value``/``count`` rows that facet queries return."""
    out = []
    for hit in _rows(resp, "data", token):
        if not isinstance(hit, dict):
            continue
        if isinstance(hit.get("entity"), dict):
            out.append(_shape_entity(hit["entity"]))
        elif "count" in hit:
            out.append(_clean({"value": _cut(hit.get("value"), 500), "count": hit["count"]}))
    return out


def _kg_output(query: str, resp: Any, records: list[dict[str, Any]], limit: int, note: str = "") -> str:
    # The echoed query is capped so that it cannot crowd out the results.
    head: dict[str, Any] = {"query": cut_json(query, limit // 4), "hits": resp.get("hits")}
    if note:
        head["note"] = cut_json(note, limit // 4)
    return fit_records(head, records, limit)


def _tool(name: str, description: str, func: Any, model: type[BaseModel]) -> FunctionTool:
    install_httpx_token_filter()  # standalone factories may be used without DiffbotTools
    return FunctionTool(
        name=name,
        description=description,
        func=func,
        input_model=model,
        approval_mode="never_require",
        # Results are third-party web content; prompt-injection middleware reads this label.
        additional_properties={"source_integrity": "untrusted"},
    )


def _build(builder: Any, **kwargs: Any) -> str:
    try:
        return builder(**kwargs)
    except ValueError as e:  # unreachable after model validation; defensive
        raise ToolExecutionException(str(e)) from None


# --------------------------------------------------------------------------- factories


def web_search_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    _check_limits(max_results=max_results, max_content_chars=max_content_chars)

    async def diffbot_web_search(query: str) -> str:
        logger.debug("diffbot_web_search")
        async with diffbot_errors(client.token):
            resp: Any = await client.web_search(query, num_results=max_results)
            rows = _rows(resp, "search_results", client.token)
            results = [_shape_web_result(r, max_content_chars) for r in rows]
            head = {"query": cut_json(query, max_content_chars // 4)}
            if results:
                # Split what titles and URLs leave over between the page texts, so that all results fit.
                fixed = len(dumps(head)) + 50 + sum(len(dumps({**r, "content": ""})) + 2 for r in results)
                per = min(max_content_chars // max_results, max(200, (max_content_chars - fixed) // len(results)))
                for r in results:
                    if isinstance(r.get("content"), str):
                        r["content"] = cut_json(r["content"], per)
            return fit_records(head, results, max_content_chars)

    return _tool("diffbot_web_search", WEB_SEARCH_DESCRIPTION, diffbot_web_search, WebSearchInput)


def extract_tool(client: DiffbotAsync, *, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS) -> FunctionTool:
    _check_limits(max_content_chars=max_content_chars)

    async def diffbot_extract(url: str, page_type: str = "analyze") -> str:
        logger.debug("diffbot_extract")
        async with diffbot_errors(client.token):
            fmt = "markdown" if page_type == "analyze" else "json"
            resp: Any = await client.extract(url, api=page_type, fmt=fmt, timeout=EXTRACT_TIMEOUT_MS)
            objs = (resp or {}).get("objects") or []
            if not objs:
                return dumps({"url": url, "content": "", "note": "No content extracted."})
            obj = objs[0]
            page_url = _cut(obj.get("pageUrl") or url, 2048)
            omitted = {"omittedObjects": len(objs) - 1} if len(objs) > 1 else {}
            if page_type == "analyze":
                content = obj.get("content") or obj.get("text") or ""
                out = {
                    "url": page_url,
                    "title": _cut(obj.get("title"), 500),
                    "type": obj.get("type"),
                    "content": content[:max_content_chars],
                    "truncated": len(content) > max_content_chars,
                    **omitted,
                }
                if not content:
                    out["note"] = "No content extracted."
                return dumps(out)
            trimmed, cut = strip_markup(dict(obj), max_content_chars)
            head = {"url": page_url, "type": page_type, **omitted}
            overhead = len(dumps({**head, "truncated": False, "object": {}})) - 2
            shrunk = fit(trimmed, max_content_chars - overhead)
            return dumps({**head, "truncated": cut or shrunk, "object": trimmed})

    return _tool("diffbot_extract", EXTRACT_DESCRIPTION, diffbot_extract, ExtractInput)


def organization_search_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    _check_limits(max_results=max_results, max_content_chars=max_content_chars)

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
            resp: Any = await client.dql(query, size=max_results)
            records = [_shape_org(e) for e in _entities(resp, client.token)]
            return _kg_output(query, resp, records, max_content_chars)

    return _tool("diffbot_search_organizations", ORG_DESCRIPTION, diffbot_search_organizations, OrganizationSearchInput)


def person_search_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    _check_limits(max_results=max_results, max_content_chars=max_content_chars)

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
            resp: Any = await client.dql(query, size=max_results)
            records = [_shape_person(e, employer, title) for e in _entities(resp, client.token)]
            return _kg_output(query, resp, records, max_content_chars)

    return _tool("diffbot_search_people", PERSON_DESCRIPTION, diffbot_search_people, PersonSearchInput)


def _today() -> dt.date:
    return dt.date.today()


async def _article_dql(client: DiffbotAsync, query: str, size: int, *, archive: bool) -> Any:
    if not archive:
        return await client.dql(query, size=size)
    # Diffbot documents searchArchive as a query parameter and client.dql() can only add to the body,
    # so build the request here and send it in both places.
    response = await client.request(
        "POST",
        client.dql_url,
        params={"token": client.token, "searchArchive": 1},
        json={"query": query, "size": size, "searchArchive": 1},
    )
    return response.json()


def news_search_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    _check_limits(max_results=max_results, max_content_chars=max_content_chars)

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
        archive = any(d is not None and (_today() - d).days > ARCHIVE_AFTER_DAYS for d in (since, until))
        async with diffbot_errors(client.token):
            resp: Any = await _article_dql(client, query, max_results, archive=archive)
            records = [_shape_article(e) for e in _entities(resp, client.token)]
            # Diffbot explains here when it changed the query, e.g. limited it to recent articles.
            reasons = [r.get("reason") for r in resp.get("rewrites") or [] if isinstance(r, dict)]
            note = "; ".join(str(r) for r in reasons if r)
            return _kg_output(query, resp, records, max_content_chars, note)

    return _tool("diffbot_search_news", NEWS_DESCRIPTION, diffbot_search_news, NewsSearchInput)


def dql_tool(
    client: DiffbotAsync, *, max_results: int = DEFAULT_MAX_RESULTS, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
) -> FunctionTool:
    _check_limits(max_results=max_results, max_content_chars=max_content_chars)

    async def diffbot_dql(query: str, offset: int = 0) -> str:
        logger.debug("diffbot_dql query=%s", query)
        async with diffbot_errors(client.token):
            resp: Any = await client.dql(query, size=max_results, from_=offset)
            return _kg_output(query, resp, _dql_records(resp, client.token), max_content_chars)

    return _tool("diffbot_dql", DQL_DESCRIPTION, diffbot_dql, DqlInput)


# An unclosed block runs to the end of the text.
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)


def ask_tool(client: DiffbotAsync, *, max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS) -> FunctionTool:
    _check_limits(max_content_chars=max_content_chars)

    async def diffbot_ask(question: str, json_schema: dict[str, Any] | None = None) -> str:
        logger.debug("diffbot_ask")
        messages: Any = [{"role": "user", "content": question}]
        async with diffbot_errors(client.token):
            if json_schema is not None:
                answer: Any = await client.ask_json(messages, schema=json_schema)
                if len(dumps(answer)) > max_content_chars:
                    # Cut JSON would no longer match the schema.
                    raise ToolExecutionException(
                        f"The Diffbot answer is over the {max_content_chars} character limit. "
                        "Ask for less or use a smaller schema."
                    )
                return dumps({"answer": answer})
            text = "".join([c async for c in client.ask(messages)])
            text = _THINK.sub("", text).strip()
            if not text:
                raise ToolExecutionException("Diffbot returned an empty answer.")
            return dumps({"answer": text[:max_content_chars], "truncated": len(text) > max_content_chars})

    return _tool("diffbot_ask", ASK_DESCRIPTION, diffbot_ask, AskInput)

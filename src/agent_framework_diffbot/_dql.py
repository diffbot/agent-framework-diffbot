"""Injection-safe DQL builders. Pure functions, no I/O."""

from __future__ import annotations

import datetime as dt
import re
from urllib.parse import urlsplit

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_LANG = re.compile(r"^[a-z]{2}$")


def quote(value: str) -> str:
    """Return ``value`` as a DQL string literal; rejects empty values and control characters."""
    v = value.strip()
    if not v:
        raise ValueError("search values must not be empty")
    if _CONTROL.search(v):
        raise ValueError("search values must not contain newlines or control characters")
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def normalize_homepage(value: str) -> str:
    """``https://www.Diffbot.com:443/products?x=1`` -> ``diffbot.com`` (the host only)."""
    v = value.strip().lower()
    if "://" not in v:
        v = "//" + v
    v = re.sub(r"^www\.", "", urlsplit(v).hostname or "")
    if not v:
        raise ValueError("homepage must not be empty")
    return v


def _num(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else str(n)


def _range(field: str, lo: float | None, hi: float | None, parts: list[str]) -> None:
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"minimum for {field} must not exceed the maximum")
    if lo is not None:
        parts.append(f"{field}>={_num(lo)}")
    if hi is not None:
        parts.append(f"{field}<={_num(hi)}")


def build_organization_query(
    *,
    name: str | None = None,
    homepage: str | None = None,
    industry: str | None = None,
    city: str | None = None,
    country: str | None = None,
    min_employees: int | None = None,
    max_employees: int | None = None,
    min_revenue: float | None = None,
    max_revenue: float | None = None,
    is_public: bool | None = None,
) -> str:
    parts = ["type:Organization"]
    n = len(parts)
    if name is not None:
        parts.append(f"name:{quote(name)}")
    if homepage is not None:
        parts.append(f"homepageUri:{quote(normalize_homepage(homepage))}")
    if industry is not None:
        parts.append(f"categories.name:{quote(industry)}")
    if city is not None:
        parts.append(f"location.city.name:{quote(city)}")
    if country is not None:
        parts.append(f"location.country.name:{quote(country)}")
    _range("nbEmployees", min_employees, max_employees, parts)
    _range("revenue.value", min_revenue, max_revenue, parts)
    if is_public is not None:
        parts.append(f"isPublic:{'true' if is_public else 'false'}")
    if len(parts) == n:
        raise ValueError("at least one search filter is required")
    if name is None and homepage is None:
        parts.append("sortBy:importance")
    return " ".join(parts)


def build_person_query(
    *,
    name: str | None = None,
    employer: str | None = None,
    title: str | None = None,
    city: str | None = None,
    country: str | None = None,
) -> str:
    parts = ["type:Person"]
    if name is not None:
        parts.append(f"name:{quote(name)}")
    if employer is not None or title is not None:
        inner = []
        if employer is not None:
            inner.append(f"employer.name:{quote(employer)}")
        if title is not None:
            inner.append(f"title:{quote(title)}")
        inner.append("isCurrent:true")
        parts.append("employments.{" + " ".join(inner) + "}")
    if city is not None:
        parts.append(f"location.city.name:{quote(city)}")
    if country is not None:
        parts.append(f"location.country.name:{quote(country)}")
    if len(parts) == 1:
        raise ValueError("at least one search filter is required")
    if name is None:
        parts.append("sortBy:importance")
    return " ".join(parts)


def build_article_query(
    *,
    mentions: str | None = None,
    text: str | None = None,
    title: str | None = None,
    publisher: str | None = None,
    language: str | None = None,
    since: dt.date | None = None,
    until: dt.date | None = None,
) -> str:
    if mentions is None and text is None and title is None and publisher is None:
        raise ValueError("at least one of mentions, text, title or publisher is required")
    parts = ["type:Article"]
    if mentions is not None:
        parts.append(f"tags.label:{quote(mentions)}")
    if text is not None:
        parts.append(f"text:{quote(text)}")
    if title is not None:
        parts.append(f"title:{quote(title)}")
    if publisher is not None:
        parts.append(f"siteName:{quote(publisher)}")
    if language is not None:
        if not _LANG.match(language):
            raise ValueError("language must be a two-letter lowercase ISO 639-1 code")
        parts.append(f"language:{quote(language)}")
    if since is not None and until is not None and since > until:
        raise ValueError("since must not be after until")
    if since is not None:
        parts.append(f"date>={quote(since.isoformat())}")
    if until is not None:
        parts.append(f"date<={quote(until.isoformat())}")
    parts.append("sortBy:date")
    return " ".join(parts)

import datetime as dt
import re

import pytest

from agent_framework_diffbot._dql import (
    build_article_query,
    build_organization_query,
    build_person_query,
    normalize_homepage,
    quote,
)


@pytest.mark.parametrize(
    ("raw", "out"),
    [
        ('foo" OR type:Person', '"foo\\" OR type:Person"'),
        ("a\\b", '"a\\\\b"'),
        ("trail\\", '"trail\\\\"'),
        ('\\"', '"\\\\\\""'),
        ("Zürich 東京 🚀", '"Zürich 東京 🚀"'),
        ("  padded  ", '"padded"'),
    ],
)
def test_quote(raw, out):
    assert quote(raw) == out


@pytest.mark.parametrize("raw", ["", "   ", "a\nb", "a\rb", "a\tb", "a\x00b"])
def test_quote_rejects(raw):
    with pytest.raises(ValueError):
        quote(raw)


@pytest.mark.parametrize(
    ("raw", "out"),
    [
        ("https://www.Diffbot.com/products", "diffbot.com"),
        ("diffbot.com", "diffbot.com"),
        ("http://example.org/", "example.org"),
    ],
)
def test_normalize_homepage(raw, out):
    assert normalize_homepage(raw) == out


def test_org_full():
    q = build_organization_query(
        name="Acme",
        industry="Software Companies",
        country="Germany",
        min_employees=50,
        max_employees=500,
        is_public=False,
    )
    assert q == (
        'type:Organization name:"Acme" categories.name:"Software Companies" location.country.name:"Germany" '
        "nbEmployees>=50 nbEmployees<=500 isPublic:false"
    )


def test_org_without_name_sorts_by_importance():
    assert build_organization_query(country="Germany").endswith("sortBy:importance")


def test_org_homepage_and_revenue():
    q = build_organization_query(homepage="https://www.diffbot.com/x", min_revenue=1000000.0)
    assert q == 'type:Organization homepageUri:"diffbot.com" revenue.value>=1000000'


def test_person():
    assert (
        build_person_query(name="Jo", employer="Diffbot", title="CEO")
        == 'type:Person name:"Jo" employments.{employer.name:"Diffbot" title:"CEO" isCurrent:true}'
    )
    assert 'employments.{employer.name:"D" isCurrent:true}' in build_person_query(employer="D")
    assert 'employments.{title:"CEO" isCurrent:true}' in build_person_query(title="CEO")


def test_article():
    q = build_article_query(mentions="Diffbot", language="en", since=dt.date(2026, 1, 1), until=dt.date(2026, 2, 1))
    assert q == 'type:Article tags.label:"Diffbot" language:"en" date>="2026-01-01" date<="2026-02-01" sortBy:date'


@pytest.mark.parametrize(
    "call",
    [
        lambda: build_organization_query(),
        lambda: build_person_query(),
        lambda: build_organization_query(name="a", min_employees=5, max_employees=1),
        lambda: build_article_query(mentions="a", since=dt.date(2026, 2, 1), until=dt.date(2026, 1, 1)),
        lambda: build_article_query(mentions="a", language="english"),
        lambda: build_article_query(language="en"),
    ],
)
def test_builder_errors(call):
    with pytest.raises(ValueError):
        call()


def _unquoted(q: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', q)


@pytest.mark.parametrize("evil", ['x" type:Person', 'x\\" type:Person', '" OR type:Person "', "\\"])
def test_injection(evil):
    for q in (
        build_organization_query(name=evil),
        build_person_query(name=evil, employer=evil),
        build_article_query(mentions=evil, title=evil),
    ):
        assert _unquoted(q).count("type:") == 1


@pytest.mark.parametrize(
    "raw",
    [
        "https://www.example.com?x=1",
        "example.com:8080",
        "HTTP://user@WWW.Example.com:443/a#b",
        "www.example.com#top",
    ],
)
def test_normalize_homepage_keeps_host_only(raw):
    assert normalize_homepage(raw) == "example.com"

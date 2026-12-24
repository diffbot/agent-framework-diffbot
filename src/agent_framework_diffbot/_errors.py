"""Map SDK/transport errors to token-free ``ToolExecutionException``s."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from agent_framework.exceptions import ToolExecutionException
from diffbot.errors import (
    APIError,
    AuthError,
    DiffbotError,
    ExtractionError,
    NotFoundError,
    RateLimitError,
    ValidationError,
)

_MAX = 300


def redact(text: str, token: str | None) -> str:
    if token:
        text = text.replace(token, "***")
    return text[:_MAX]


def _message(exc: BaseException, token: str | None) -> str:
    if isinstance(exc, AuthError):
        return (
            f"Diffbot rejected the API token (HTTP {exc.status_code}). "
            "Check DIFFBOT_API_TOKEN or the api_token argument."
        )
    if isinstance(exc, RateLimitError):
        msg = "Diffbot rate limit reached (HTTP 429)."
        if exc.retry_after:
            msg += f" Retry after {exc.retry_after}s."
        return msg
    if isinstance(exc, NotFoundError):
        return "Diffbot returned HTTP 404 (not found)."
    if isinstance(exc, ExtractionError):
        return f"Diffbot could not extract this page (error {exc.error_code}): {redact(str(exc.error), token)}"
    if isinstance(exc, APIError):
        msg = f"Diffbot API error (HTTP {exc.status_code})"
        if exc.message:
            msg += f": {redact(exc.message, token)}"
        return msg
    if isinstance(exc, ValidationError):
        return f"Diffbot request failed: {redact(str(exc), token)}"
    if isinstance(exc, httpx.TimeoutException):
        return "The Diffbot request timed out."
    if isinstance(exc, httpx.HTTPError):
        # str(exc) may contain the request URL, which carries token=.
        return f"Could not reach Diffbot ({type(exc).__name__})."
    if isinstance(exc, (httpx.InvalidURL, ValueError, TypeError, KeyError, AttributeError)):
        # A response the SDK or the result shaping could not read.
        return "Diffbot returned an unexpected response."
    if isinstance(exc, RuntimeError):
        return "The Diffbot request failed. The client or its event loop may be closed."
    return f"Diffbot error: {redact(str(exc), token)}"


def to_tool_exception(exc: BaseException, *, token: str | None) -> ToolExecutionException:
    return ToolExecutionException(_message(exc, token))


@asynccontextmanager
async def diffbot_errors(token: str | None) -> AsyncIterator[None]:
    try:
        yield
    except (
        DiffbotError,
        httpx.HTTPError,
        httpx.InvalidURL,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
    ) as exc:
        raise to_tool_exception(exc, token=token) from None

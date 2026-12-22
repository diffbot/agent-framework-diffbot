"""Redact the Diffbot API token from httpx request logs."""

from __future__ import annotations

import logging
import re

_TOKEN_RE = re.compile(r"([?&]token=)[^&\s\"']+")


class _TokenRedactingFilter(logging.Filter):
    """Rewrite ``token=<value>`` query values to ``token=***`` in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # never break logging
            return True
        redacted = _TOKEN_RE.sub(r"\1***", message)
        if redacted != message:
            record.msg = redacted
            record.args = None
        return True


def install_httpx_token_filter() -> None:
    """Attach the redacting filter to the ``httpx`` logger once (idempotent)."""
    httpx_logger = logging.getLogger("httpx")
    if any(isinstance(f, _TokenRedactingFilter) for f in httpx_logger.filters):
        return
    httpx_logger.addFilter(_TokenRedactingFilter())

"""Structured logging helper with sensitive-field redaction (NFR-019)."""

from __future__ import annotations

import logging
import sys

REDACTED_KEYS = ("password", "secret", "token", "authorization", "api_key")


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        lowered = message.lower()
        for key in REDACTED_KEYS:
            if f"{key}=" in lowered:
                return "[REDACTED LOG ENTRY]"
        return message


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        RedactingFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)

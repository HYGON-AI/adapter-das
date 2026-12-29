# SPDX-License-Identifier: Apache-2.0
"""Bounded, text-free diagnostics for incomplete vLLM responses."""


def repeated_tail(value):
    """Detect an exact period of 1–32 characters in the last 2048 characters."""
    if not isinstance(value, str) or len(value) < 2048:
        return False
    tail = value[-2048:]
    return any(tail[period:] == tail[:-period] for period in range(1, 33))


def _field_status(value):
    if value is None:
        return "empty"
    if not isinstance(value, str):
        return "invalid"
    if not value.strip():
        return "empty"
    return "repeated_tail" if repeated_tail(value) else "present"


def truncation_status(message):
    """Summarize OpenAI chat fields without including any response text."""
    if not isinstance(message, dict):
        return "reasoning=unknown, content=unknown"
    reasoning = message.get("reasoning")
    if reasoning is None or reasoning == "":
        reasoning = message.get("reasoning_content")
    return f"reasoning={_field_status(reasoning)}, content={_field_status(message.get('content'))}"

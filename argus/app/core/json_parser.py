"""
Shared structured-output JSON parser for ARGUS agents.

Uses a balanced-brace character scanner instead of greedy regex so that
braces inside quoted strings or model reasoning traces are handled correctly.

API:
    extract_json_object(text: str) -> str
        Returns the first well-formed JSON object substring, or raises JSONExtractionError.
    parse_and_validate(text: str, schema_cls: type[T]) -> T
        Extracts, parses and Pydantic-validates in one call.
"""
from __future__ import annotations
import json
import re
from typing import Any, Optional, Type, TypeVar

T = TypeVar("T")


class JSONExtractionError(ValueError):
    """Raised when no well-formed JSON object can be extracted."""


def extract_json_object(text: str) -> str:
    """
    Extract the first complete JSON object from *text* using balanced-brace scanning.

    Algorithm:
    1. If text contains a markdown fence ```json ... ```, extract the content inside.
    2. Otherwise, scan character by character, tracking:
       - brace depth
       - whether we're inside a JSON string (handle escaped quotes \\\")
    3. Return the first substring from opening { to its matching closing }.
    4. Raise JSONExtractionError if no complete object is found.
    """
    text = text.strip()

    # Step 1: Try markdown fence first (most reliable signal)
    fenced = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass  # fall through to scanner

    # Step 2: Balanced-brace scanner
    start = -1
    depth = 0
    in_string = False
    escape_next = False

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                candidate = text[start:i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    # Reset and keep scanning for another candidate
                    start = -1
                    depth = 0

    if depth > 0 or in_string:
        raise JSONExtractionError(
            f"Incomplete or truncated JSON object (unclosed depth={depth}, in_string={in_string}, length={len(text)})."
        )

    raise JSONExtractionError(
        f"No complete JSON object found in text (length={len(text)}). "
        f"First 200 chars: {text[:200]!r}"
    )


def safe_parse(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from text. Raises JSONExtractionError or json.JSONDecodeError."""
    json_str = extract_json_object(text)
    return json.loads(json_str)


def parse_and_validate(text: str, schema_cls: Type[T]) -> T:
    """Extract JSON from text and validate it against a Pydantic model class."""
    data = safe_parse(text)
    return schema_cls.model_validate(data)  # type: ignore[attr-defined]

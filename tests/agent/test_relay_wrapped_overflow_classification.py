"""Regression tests: a relay/proxy that wraps an upstream context-overflow rejection must
still be classified as ``context_overflow`` so the compression-recovery path runs.

Incident (2026-12-22 07:53, session 20261221_105727_655da363): relay_router (LocalAI0 :8309)
forwarded a request to an upstream vLLM that rejected it with HTTP 400
``request exceeds the context window``. relay_router stamped that as HTTP 502
``type=relay_router_error`` with the original body nested (as a JSON *string*) in
``upstream_body``. Hermes' classifier only ever saw the top-level message
("relay relay-8000 returned HTTP 400") and the 502 status, so ``_by_status`` filed it under
``server_error`` and the overflow wording — buried in ``upstream_body`` — was invisible to
every message/code scan. The turn fell back instead of compressing, even though compression
was exactly the cure.
"""

import json
from types import SimpleNamespace

from agent.error_classifier import FailoverReason, classify_api_error


class MockAPIError(Exception):
    """Simulates an OpenAI SDK APIStatusError (carries .status_code and .body)."""

    def __init__(self, message, status_code=None, body=None, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}
        self.response = SimpleNamespace(headers=headers or {})


# The exact upstream vLLM rejection relay_router nested inside its 502 wrapper.
_UPSTREAM_OVERFLOW_BODY = json.dumps({
    "error": {
        "type": "invalid_request_error",
        "message": (
            "request exceeds the context window: prompt (254259 tokens) + "
            "max tokens (8192) exceeds the context (262144); requests are "
            "never truncated. Send a smaller max_tokens (at most 7877 here)."
        ),
    }
})

_RELAY_WRAPPER_BODY = {
    "error": {
        "message": "relay relay-8000 returned HTTP 400",
        "type": "relay_router_error",
        "status": 502,
        "upstream_status": 400,
        "upstream_body": _UPSTREAM_OVERFLOW_BODY,
    }
}


def test_relay_wrapped_context_overflow_is_classified_as_overflow():
    """The bug: a wrapped upstream overflow must reach the compression-recovery path."""
    e = MockAPIError(
        "Error code: 502 - relay relay-8000 returned HTTP 400",
        status_code=502,
        body=_RELAY_WRAPPER_BODY,
    )
    result = classify_api_error(e, provider="custom", model="qwen38-relay-8000")
    assert result.reason == FailoverReason.context_overflow
    assert result.should_compress is True


def test_relay_wrapped_genuine_upstream_500_stays_server_error():
    """Guard against over-reach: unwrapping must NOT turn a real upstream outage into
    'compress'. A relay-wrapped 500 (no overflow signature) keeps its server_error verdict."""
    upstream = json.dumps({"error": {"type": "server_error", "message": "internal server error"}})
    body = {"error": {"message": "relay relay-8000 returned HTTP 500", "type": "relay_router_error",
                      "status": 502, "upstream_status": 500, "upstream_body": upstream}}
    e = MockAPIError("Error code: 502 - relay relay-8000 returned HTTP 500", status_code=502, body=body)
    result = classify_api_error(e, provider="custom")
    assert result.reason != FailoverReason.context_overflow
    assert result.should_compress is False


def test_relay_wrapped_memory_ceiling_is_not_overflow():
    """Guard: a bytes-based memory-ceiling upstream keeps its own verdict, never overflow
    (memory-ceiling codes are checked before the token-based overflow patterns)."""
    upstream = json.dumps({"error": {"code": "prefill_memory_exceeded",
                                     "message": "prefill memory exceeded the 8GB cap"}})
    body = {"error": {"message": "relay relay-8000 returned HTTP 502", "type": "relay_router_error",
                      "status": 502, "upstream_status": 502, "upstream_body": upstream}}
    e = MockAPIError("Error code: 502 - relay relay-8000 returned HTTP 502", status_code=502, body=body)
    result = classify_api_error(e, provider="custom")
    assert result.reason != FailoverReason.context_overflow
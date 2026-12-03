from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import uuid
from typing import Any, NoReturn

from unified_ai_client.exceptions import NonRetryableHttpError, ProviderHttpError

_log = logging.getLogger("unified_ai_client.http")

_TRANSIENT_CLIENT_STATUSES: frozenset[int] = frozenset({408, 409, 425, 429})
"""4xx codes a later attempt can still succeed on.

Every other 4xx is settled the moment the server answers: a malformed payload,
an unknown model or a rejected credential produces the same status however many
times it is sent. These four do not. 408 and 425 are the server asking for the
request again, 409 is a state conflict that another request may clear, and 429
is a rate limit that the backoff exists precisely to wait out.
"""

_SETTLED_SERVER_STATUSES: frozenset[int] = frozenset({501})
"""5xx codes that are settled rather than transient.

The 5xx range stays retryable, an overloaded or restarting server being the
normal reason for one, except 501 Not Implemented, which says the server does
not do what was asked. Ollama answers it for media sent to an embedding model
without the encoder, and the next attempt gets the same answer.
"""

def is_settled_status(code: int) -> bool:
    """Whether an error status will come back identically on every attempt.

    The one rule for what ``with_retry()`` must not retry, shared by this
    module and the ``google`` adapter, whose SDK raises errors of its own.

    Args:
        code: The HTTP status of the error response.

    Returns:
        True for a 4xx outside ``_TRANSIENT_CLIENT_STATUSES`` and for a 5xx in
        ``_SETTLED_SERVER_STATUSES``.
    """
    if 400 <= code < 500:
        return code not in _TRANSIENT_CLIENT_STATUSES
    return code in _SETTLED_SERVER_STATUSES


_MAX_DETAIL_CHARS: int = 500
"""Cap on the message carried in the exception.

An endpoint behind a misconfigured proxy answers with an HTML page, not JSON.
That whole page inside an exception message makes the traceback unreadable
without adding anything, so it is truncated here and logged in full at DEBUG.
"""


def _extract_detail(body: str) -> str:
    """Pull the provider's own error message out of a response body.

    The three transports this module serves report errors in three shapes, and
    all three are read here so that no adapter has to know about the others:

    - OpenAI-compatible: ``{"error": {"message": ..., "type": ...}}``
    - Anthropic: ``{"type": "error", "error": {"type": ..., "message": ...}}``
    - Ollama: ``{"error": "model 'x' not found"}``, a string rather than an
      object.

    Every step is guarded. A body that is not JSON, or is JSON of an
    unanticipated shape, degrades to the raw text: replacing an HTTP failure
    with a parsing failure would hide the very thing the caller needs to see.

    Args:
        body: The response body, already decoded to text.

    Returns:
        The extracted message, truncated to a readable length, or an empty
        string when the body carried nothing at all.
    """
    detail = ""
    stripped = body.strip()
    if not stripped:
        return ""

    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        parsed = None

    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            detail = str(error.get("message") or error.get("type") or "")
        elif isinstance(error, str):
            detail = error
        if not detail:
            message = parsed.get("message") or parsed.get("detail")
            if isinstance(message, str):
                detail = message

    if not detail:
        detail = stripped

    if len(detail) > _MAX_DETAIL_CHARS:
        _log.debug("Full error body (%d chars): %s", len(body), body)
        detail = detail[:_MAX_DETAIL_CHARS] + "..."
    return detail


def _raise_for_http_error(exc: urllib.error.HTTPError, url: str) -> NoReturn:
    """Re-raise an HTTPError as the typed error the retry wrapper understands.

    Reading the body is the whole point: without it the caller sees
    "HTTP Error 400: Bad Request" and has no way to learn which field the
    provider rejected.

    Args:
        exc: The exception urllib raised.
        url: The URL that was requested, for the error message.

    Raises:
        NonRetryableHttpError: For a 4xx other than the transient ones.
        ProviderHttpError: For every other status.
    """
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - a body we cannot read must not mask the status
        body = ""
    finally:
        # The body has been consumed, so release the underlying connection here
        # rather than leaving it to the garbage collector.
        try:
            exc.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            pass

    detail = _extract_detail(body) or (exc.reason or "")
    if is_settled_status(exc.code):
        raise NonRetryableHttpError(url, exc.code, detail, exc.hdrs, body) from exc
    raise ProviderHttpError(url, exc.code, detail, exc.hdrs, body) from exc


def post_json(
    url: str,
    payload: dict[str, Any],
    timeout: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST a JSON payload and return the parsed JSON response.

    The single transport every urllib-backed adapter goes through, so error
    classification is written once instead of once per provider.

    Args:
        url: Absolute URL to post to.
        payload: Request payload, serialised as JSON.
        timeout: Seconds to wait for the response.
        headers: Extra headers, typically authentication. ``Content-Type`` is
            always set and cannot be overridden.

    Returns:
        The parsed JSON response.

    Raises:
        NonRetryableHttpError: On a 4xx other than 408/409/425/429, or a 501.
        ProviderHttpError: On any other HTTP error response.
        urllib.error.URLError: On a connection failure, which stays retryable.
        json.JSONDecodeError: If the response body is not JSON.
    """
    request_headers: dict[str, str] = dict(headers or {})
    request_headers["Content-Type"] = "application/json"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _raise_for_http_error(exc, url)


def post_multipart(
    url: str,
    field: str,
    filename: str,
    data: bytes,
    mime_type: str,
    timeout: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST one file as ``multipart/form-data`` and return the parsed JSON response.

    Built by hand so no dependency is needed for a single file part. The body is
    assembled in memory, so the whole file is read first: fine for the sizes a
    Files API accepts per upload, and the reason the caller passes ``data``
    rather than a stream.

    Args:
        url: Absolute URL to post to.
        field: Name of the form field that carries the file.
        filename: File name sent in the part's ``Content-Disposition``.
        data: The file's content.
        mime_type: The part's ``Content-Type``.
        timeout: Seconds to wait for the response.
        headers: Extra headers, typically authentication. ``Content-Type`` is
            always set, with the boundary, and cannot be overridden.

    Returns:
        The parsed JSON response.

    Raises:
        NonRetryableHttpError: On a 4xx other than 408/409/425/429, or a 501.
        ProviderHttpError: On any other HTTP error response.
        urllib.error.URLError: On a connection failure, which stays retryable.
        json.JSONDecodeError: If the response body is not JSON.
    """
    boundary = f"uac-{uuid.uuid4().hex}"
    # Quotes and line breaks would end the header early; nothing else in a file
    # name can break the part.
    safe_name = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{safe_name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    request_headers: dict[str, str] = dict(headers or {})
    request_headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(
        url, data=head + data + tail, headers=request_headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _raise_for_http_error(exc, url)


def delete(
    url: str,
    timeout: int,
    headers: dict[str, str] | None = None,
) -> None:
    """Send a DELETE request, discarding whatever body comes back.

    Args:
        url: Absolute URL of the resource to delete.
        timeout: Seconds to wait for the response.
        headers: Extra headers, typically authentication.

    Raises:
        NonRetryableHttpError: On a 4xx other than 408/409/425/429, or a 501.
        ProviderHttpError: On any other HTTP error response.
        urllib.error.URLError: On a connection failure.
    """
    req = urllib.request.Request(url, headers=dict(headers or {}), method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        _raise_for_http_error(exc, url)


def is_reachable(url: str, timeout: float) -> bool:
    """Whether a server answers at ``url`` at all.

    Any HTTP response counts, a 4xx included: a server that rejects the request
    is still running. Only a failure to connect or to answer in time means it is
    not. Never raises, which is what lets ``list_providers()`` probe a machine
    with nothing installed.

    Args:
        url: Absolute URL to request.
        timeout: Seconds to wait for the response.

    Returns:
        True if the server responded, False otherwise.
    """
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except urllib.error.HTTPError as exc:
        exc.close()
        return True
    except (OSError, ValueError):
        return False


def get_json(
    url: str,
    timeout: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """GET a URL and return the parsed JSON response.

    Args:
        url: Absolute URL to fetch.
        timeout: Seconds to wait for the response.
        headers: Extra headers, typically authentication.

    Returns:
        The parsed JSON response.

    Raises:
        NonRetryableHttpError: On a 4xx other than 408/409/425/429, or a 501.
        ProviderHttpError: On any other HTTP error response.
        urllib.error.URLError: On a connection failure, which stays retryable.
        json.JSONDecodeError: If the response body is not JSON.
    """
    req = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _raise_for_http_error(exc, url)


def get_bytes(
    url: str,
    timeout: int,
    headers: dict[str, str] | None = None,
) -> tuple[bytes, str | None]:
    """GET a URL and return the raw body, for a file download.

    Args:
        url: Absolute URL to fetch.
        timeout: Seconds to wait for the response.
        headers: Extra headers, typically authentication.

    Returns:
        The body and the media type the server declared, without parameters,
        or None when it declared none.

    Raises:
        NonRetryableHttpError: On a 4xx other than 408/409/425/429, or a 501.
        ProviderHttpError: On any other HTTP error response.
        urllib.error.URLError: On a connection failure.
    """
    req = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type")
            media_type = content_type.split(";")[0].strip() if content_type else None
            return resp.read(), media_type or None
    except urllib.error.HTTPError as exc:
        _raise_for_http_error(exc, url)

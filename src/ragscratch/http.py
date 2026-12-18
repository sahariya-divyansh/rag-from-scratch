"""A tiny JSON-over-HTTP helper built on urllib, so the project needs no HTTP client library."""

import json
import urllib.error
import urllib.request


class APIError(RuntimeError):
    pass


def post_json(url: str, payload: dict, api_key: str | None = None, timeout: float = 120) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        raise APIError(f"{url} returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise APIError(
            f"could not reach {url} ({e.reason}). Is the server running? "
            "For a local model start Ollama, or set LLM_BASE_URL / LLM_API_KEY for a hosted one."
        ) from e

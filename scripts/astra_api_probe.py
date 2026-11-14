"""Workspace-local model connection probe; no simulator or GPU imports."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from astra_models import DEFAULT_MODEL, SUPPORTED_MODELS

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://api.openai.com/v1/responses"
MODEL = DEFAULT_MODEL


def load_key(config: Path) -> str:
    config = config.resolve()
    if not config.is_relative_to(ROOT):
        raise ValueError("Configuration must stay inside REGRIND")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and config.is_file():
        with config.open(encoding="utf-8") as stream:
            settings = json.load(stream)
        if not isinstance(settings, dict):
            raise ValueError("Configuration must be a JSON object")
        value = settings.get("api_key", "")
        if not isinstance(value, str):
            raise ValueError("api_key must be a string")
        key = value.strip()
    if "\r" in key or "\n" in key:
        raise ValueError("API key must not contain line breaks")
    return key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/astra_api.local.json")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=MODEL)
    parser.add_argument("--send", action="store_true", help="Send exactly one small API request; no retries")
    parser.add_argument("--self-test", action="store_true", help="Validate local request structure without network or credentials")
    args = parser.parse_args()
    if args.send and args.self_test:
        parser.error("--send and --self-test are mutually exclusive")
    payload = {
        "model": args.model,
        "input": "Reply with exactly OK. This is an API connectivity test.",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 1024,
        "store": False,
    }
    encoded = json.dumps(payload).encode("utf-8")
    if args.self_test:
        decoded = json.loads(encoded)
        assert decoded["model"] == args.model
        assert decoded["store"] is False
        assert decoded["max_output_tokens"] == 1024
        print(json.dumps({"status": "local_check_passed", "model": args.model, "network_used": False}))
        return 0
    try:
        key = load_key(args.config)
    except (ValueError, OSError):
        print("Configuration error: check the workspace JSON file and api_key field.", file=sys.stderr)
        return 2
    if not args.send:
        print(json.dumps({"status": "configured" if key else "missing_api_key", "model": args.model,
                          "key_present": bool(key), "network_used": False}))
        return 0 if key else 2
    if not key:
        print("Missing API key: configure configs/astra_api.local.json or OPENAI_API_KEY.", file=sys.stderr)
        return 2
    request = urllib.request.Request(ENDPOINT, data=encoded, headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
    }, method="POST")
    # No custom endpoint, no automatic redirects with credentials, and no retries.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        print(json.dumps({"status": "http_error", "http_status": error.code,
                          "request_id": error.headers.get("x-request-id")}))
        return 3
    except (urllib.error.URLError, TimeoutError, OSError):
        print(json.dumps({"status": "network_error", "automatic_retry": False}))
        return 3
    except ValueError:
        print(json.dumps({"status": "invalid_api_response"}))
        return 3
    if not isinstance(result, dict):
        print(json.dumps({"status": "invalid_api_response"}))
        return 3
    output = "".join(part.get("text", "") for item in result.get("output", [])
                     if item.get("type") == "message" for part in item.get("content", [])
                     if part.get("type") == "output_text")
    success = result.get("status") == "completed" and output.strip() == "OK" and result.get("model") == args.model
    print(json.dumps({"status": "connection_verified" if success else "unexpected_response",
                      "response_status": result.get("status"), "id": result.get("id"),
                      "model": result.get("model"), "expected_reply_received": output.strip() == "OK",
                      "expected_model_received": result.get("model") == args.model,
                      "usage": result.get("usage")}, ensure_ascii=False))
    return 0 if success else 4


if __name__ == "__main__":
    sys.exit(main())

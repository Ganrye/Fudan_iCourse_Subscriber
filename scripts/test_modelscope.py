"""Make one ModelScope chat request. No SDK retries, redirects or course data."""

import http.client
import json
import os
import sys
from urllib.parse import urlsplit


BASE_URL = "https://api-inference.modelscope.cn/v1"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def classify_error(status: int, body: str) -> str:
    try:
        # Decode escaped Unicode messages without changing the logged body.
        detail = str(json.loads(body)).lower()
    except ValueError:
        detail = body.lower()
    if "no provider" in detail or "无可用供应商" in detail:
        return "no_provider"
    if status == 402 or any(term in detail for term in (
        "insufficient_quota", "insufficient quota", "quota exceeded",
        "quota_exceeded", "quota exhausted", "quota has been exhausted",
        "exceeded your current quota", "out of quota", "insufficient balance",
        "insufficient credits", "insufficient_balance", "额度不足", "额度已用尽",
        "额度用完", "余额不足", "魔粒不足", "配额不足", "超出配额",
    )):
        return "quota_exhausted"
    if status in (401, 403) or "invalid_api_key" in detail:
        return "authentication_or_permission"
    if status == 429:
        return "rate_limited"
    return "invalid_response" if 200 <= status < 300 else "http_error"


def main() -> int:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    base = os.environ.get("DASHSCOPE_BASE_URL", "").strip() or BASE_URL
    if not key:
        print("Missing DASHSCOPE_API_KEY. No request sent.", file=sys.stderr)
        return 2
    if base.rstrip("/") != BASE_URL:
        print(f"Expected DASHSCOPE_BASE_URL={BASE_URL}. No request sent.", file=sys.stderr)
        return 2

    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with only OK."}],
        "max_tokens": 512,
        "stream": False,
    })
    print(f"ModelScope model={MODEL} base_url={BASE_URL}", flush=True)
    endpoint = urlsplit(base.rstrip("/"))
    conn = http.client.HTTPSConnection(endpoint.hostname, timeout=90)
    try:
        conn.request("POST", endpoint.path + "/chat/completions", body=payload, headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        })
        response = conn.getresponse()
        status = response.status
        body = response.read().decode("utf-8", errors="replace")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        print(f"Request failed ({type(exc).__name__}): {str(exc).replace(key, '***')!r}",
              file=sys.stderr)
        return 1
    finally:
        conn.close()

    if not 200 <= status < 300:
        error = classify_error(status, body)
    else:
        try:
            content = json.loads(body)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            error = classify_error(status, body)
        else:
            if isinstance(content, str) and content.strip():
                print(f"HTTP {status} content={content.strip().replace(key, '***')!r}")
                return 0
            error = "empty_content"

    # Keep the complete error, but redact the credential even if echoed back.
    print(f"HTTP {status} {error} body={body.replace(key, '***')!r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

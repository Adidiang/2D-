"""OpenAI-compatible chat client for Qwen (DashScope or other gateways)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from modules.game_art_pipeline import config


class QwenClientError(Exception):
    pass


def chat_completions(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    base = (base_url or "").strip() or config.PIPELINE_QWEN_BASE_URL
    key = (api_key or "").strip() or config.PIPELINE_QWEN_API_KEY
    if not base:
        raise QwenClientError("PIPELINE_QWEN_BASE_URL is not set")
    if not key:
        raise QwenClientError("PIPELINE_QWEN_API_KEY is not set")

    url = base.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {
        "model": model or config.PIPELINE_QWEN_TEXT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    trust_env = str(config.PIPELINE_QWEN_TRUST_ENV or "").lower() in ("1", "true", "yes")

    try:
        with httpx.Client(timeout=120.0, trust_env=trust_env) as client:
            r = client.post(url, headers=headers, json=body)
    except httpx.ConnectError as e:
        raise QwenClientError(
            "无法连接到 Qwen API 服务器。常见原因：本机或系统环境变量里设置了 HTTP_PROXY / HTTPS_PROXY，"
            "但代理软件未运行或端口错误，导致「连接被拒绝」。"
            "请关闭代理软件、在系统设置里取消代理，或删除环境变量中的代理项；"
            "若必须经代理访问外网，请设置环境变量 PIPELINE_QWEN_TRUST_ENV=1 并保证代理可用。"
            f" 地址：{url}。原始错误：{e}"
        ) from e
    except httpx.TimeoutException as e:
        raise QwenClientError(f"连接 Qwen API 超时：{url}。{e}") from e

    if r.status_code >= 400:
        raise QwenClientError(f"HTTP {r.status_code}: {r.text[:2000]}")

    try:
        data = r.json()
    except json.JSONDecodeError as e:
        raise QwenClientError(f"响应不是合法 JSON：{r.text[:2000]}") from e
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as e:
        raise QwenClientError(f"Unexpected response: {json.dumps(data)[:2000]}") from e

"""Optional Qwen text step: enrich very short user content before template assembly (off by default)."""

from __future__ import annotations

import json
import re
from typing import Any

from modules.game_art_pipeline import config
from modules.game_art_pipeline.qwen_client import QwenClientError, chat_completions

SYSTEM = """你是游戏2D美术需求分析助手。用户会输入非常简短的中文描述（例如「一个小女孩」）。
请只输出一个 JSON 对象，不要 Markdown，格式：
{"en_keywords": "comma separated English keywords for image generation, 6-15 tags", "zh_summary": "一句中文补充，不改变用户核心主体"}
en_keywords 要小写逗号分隔的英文 tag，适合 Stable Diffusion，不要重复用户已表达的信息。"""


def _extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{[\s\S]*\}", text.strip())
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def expand_user_content(
    content: str,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Returns (enriched_content_for_template, raw_parsed_or_none)."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content.strip()},
    ]
    try:
        raw = chat_completions(
            messages,
            model=config.PIPELINE_QWEN_TEXT_MODEL,
            temperature=0.4,
            max_tokens=512,
            api_key=api_key,
            base_url=base_url,
        )
    except QwenClientError:
        return content, None
    data = _extract_json(raw)
    if not data:
        return content, None
    kw = (data.get("en_keywords") or "").strip()
    zh = (data.get("zh_summary") or "").strip()
    merged = content.strip()
    if zh:
        merged = f"{merged}，{zh}"
    if kw:
        merged = f"{merged}, {kw}"
    return merged, data

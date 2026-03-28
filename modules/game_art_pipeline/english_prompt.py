"""Utilities to keep internal SD prompt logic in English."""

from __future__ import annotations

import re

from modules.game_art_pipeline.qwen_client import QwenClientError, chat_completions

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _normalize_tags(text: str) -> str:
    t = (text or "").strip()
    t = t.replace("，", ",")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s*,\s*", ", ", t)
    return t.strip(" ,")


def to_english_tags_for_sd(
    text: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    strict: bool = True,
) -> str:
    src = _normalize_tags(text)
    if not src:
        return ""
    if not has_cjk(src):
        return src
    if not api_key and strict:
        raise ValueError("检测到中文输入。为保证内部提示词全英文，请填写 Qwen API Key。")
    if not api_key:
        return src

    system = (
        "You convert game-art prompt snippets into concise English SD tags. "
        "Output ONLY plain English phrase/tags, comma-separated. No Chinese, no markdown."
    )
    user = f"Convert to English SD tags:\n{src}"
    out = chat_completions(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        api_key=api_key,
        base_url=base_url,
        temperature=0.1,
        max_tokens=256,
    )
    out = _normalize_tags(out)
    if has_cjk(out):
        raise QwenClientError("英文化结果仍包含中文，请检查模型返回或更换模型。")
    return out

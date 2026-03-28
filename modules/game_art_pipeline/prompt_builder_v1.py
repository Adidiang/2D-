"""V1: deterministic prompt assembly from content + category/style controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


BASE_POSITIVE_SUFFIX = "masterpiece, best quality, highly detailed, clean composition"
BASE_NEGATIVE_SUFFIX = "lowres, bad anatomy, bad hands, text, watermark, blurry, worst quality"


@dataclass
class GenerationPlan:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg_scale: float
    sampler_name: str
    seed: int
    extra: dict[str, Any]


def _clamp_size(w: int, h: int, max_side: int = 2048) -> tuple[int, int]:
    w = max(64, min(w, max_side))
    h = max(64, min(h, max_side))
    w = w - (w % 8)
    h = h - (h % 8)
    return w, h


def build_generation_plan(
    content: str,
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    *,
    category_positive: str = "",
    category_negative: str = "",
    category_id: str = "",
    category_name: str = "",
    style_positive: str = "",
    style_negative: str = "",
    style_id: str = "",
    style_name: str = "",
) -> GenerationPlan:
    content = (content or "").strip()
    if not content:
        content = "subject"

    # Required first-pass composition: input content + category standard + style control.
    pos_parts: list[str] = [content]
    cp = (category_positive or "").strip()
    if cp:
        pos_parts.append(f"category standard: {cp}")
    sp = (style_positive or "").strip()
    if sp:
        pos_parts.append(f"style control: {sp}")
    pos_parts.append(BASE_POSITIVE_SUFFIX)
    prompt = ", ".join(pos_parts)

    neg_parts: list[str] = [BASE_NEGATIVE_SUFFIX]
    cn = (category_negative or "").strip()
    if cn:
        # Keep category forbidden patterns at the front for stronger effect.
        neg_parts.insert(0, cn)
    sn = (style_negative or "").strip()
    if sn:
        neg_parts.append(sn)
    negative = ", ".join(neg_parts)

    w, h = _clamp_size(width, height)

    return GenerationPlan(
        prompt=prompt,
        negative_prompt=negative,
        width=w,
        height=h,
        steps=28,
        cfg_scale=7.0,
        sampler_name="DPM++ 2M Karras",
        seed=seed,
        extra={
            "builder": "v1_template",
            "category_id": category_id,
            "category_name": category_name,
            "style_id": style_id,
            "style_name": style_name,
        },
    )

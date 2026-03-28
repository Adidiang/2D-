"""Editable style controls for game art pipeline."""

from __future__ import annotations

import json
import os
from typing import Any

from modules import paths

STYLE_FILENAME = "style_specs.json"
STYLE_DIR = os.path.join(paths.data_path, "game-art-pipeline")

DEFAULT_STYLE_SPEC: dict[str, Any] = {
    "version": 1,
    "styles": [
        {
            "id": "default",
            "name": "默认游戏美术",
            "positive": "clean composition, readable silhouette, production-ready game art",
            "negative": "messy composition, unreadable silhouette, over-noisy rendering",
        },
        {
            "id": "anime",
            "name": "二次元",
            "positive": "anime style, cel shading, clean lineart, vivid color rhythm",
            "negative": "photorealistic skin texture, uncanny realism, muddy line quality",
        },
        {
            "id": "painterly",
            "name": "厚涂插画",
            "positive": "painterly illustration, rich brush texture, controlled lighting hierarchy",
            "negative": "flat lighting, low brush definition, washed-out color range",
        },
        {
            "id": "pixel",
            "name": "像素风",
            "positive": "pixel art, crisp pixel edges, limited palette, retro game readability",
            "negative": "anti-aliased blur, smooth gradients, realistic texture noise",
        },
        {
            "id": "ui_icon",
            "name": "UI 图标",
            "positive": "game ui icon style, centered object, strong contrast, clear contour",
            "negative": "complex background, weak contrast, tiny unreadable details",
        },
    ],
}


def style_path() -> str:
    os.makedirs(STYLE_DIR, exist_ok=True)
    return os.path.join(STYLE_DIR, STYLE_FILENAME)


def _normalize(data: dict[str, Any]) -> dict[str, Any]:
    styles = data.get("styles")
    if not isinstance(styles, list):
        return json.loads(json.dumps(DEFAULT_STYLE_SPEC))
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, s in enumerate(styles):
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id", "")).strip() or f"style_{i+1}"
        if sid in seen:
            continue
        seen.add(sid)
        out.append(
            {
                "id": sid,
                "name": str(s.get("name", sid)).strip() or sid,
                "positive": str(s.get("positive", "")).strip(),
                "negative": str(s.get("negative", "")).strip(),
            }
        )
    if not out:
        return json.loads(json.dumps(DEFAULT_STYLE_SPEC))
    data["styles"] = out
    return data


def load() -> dict[str, Any]:
    p = style_path()
    if not os.path.isfile(p):
        save(DEFAULT_STYLE_SPEC.copy())
        return json.loads(json.dumps(DEFAULT_STYLE_SPEC))
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        save(DEFAULT_STYLE_SPEC.copy())
        return json.loads(json.dumps(DEFAULT_STYLE_SPEC))
    norm = _normalize(data)
    if norm != data:
        save(norm)
    return norm


def save(data: dict[str, Any]) -> None:
    p = style_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_normalize(data), f, ensure_ascii=False, indent=2)


def get_style(data: dict[str, Any], style_id: str) -> dict[str, str] | None:
    for s in data.get("styles", []):
        if s.get("id") == style_id:
            return {
                "id": str(s.get("id", "")),
                "name": str(s.get("name", "")),
                "positive": str(s.get("positive", "")),
                "negative": str(s.get("negative", "")),
            }
    return None


def dropdown_choices(data: dict[str, Any]) -> list[tuple[str, str]]:
    return [(str(s.get("name", s.get("id", ""))), str(s.get("id", ""))) for s in data.get("styles", [])]


def upsert_style(data: dict[str, Any], style_id: str, name: str, positive: str, negative: str) -> dict[str, Any]:
    styles = data.setdefault("styles", [])
    sid = (style_id or "").strip()
    if not sid:
        sid = "style_custom"
    for i, s in enumerate(styles):
        if s.get("id") == sid:
            styles[i] = {"id": sid, "name": name.strip() or sid, "positive": positive.strip(), "negative": negative.strip()}
            return data
    styles.append({"id": sid, "name": name.strip() or sid, "positive": positive.strip(), "negative": negative.strip()})
    return data


def new_style_id(data: dict[str, Any]) -> str:
    existing = {s.get("id") for s in data.get("styles", [])}
    n = 1
    while True:
        sid = f"style_custom_{n}"
        if sid not in existing:
            return sid
        n += 1

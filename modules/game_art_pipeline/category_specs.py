"""可编辑的生成对象种类与规范（存盘 JSON，附加到提示词）。"""

from __future__ import annotations

import json
import os
from typing import Any

from modules import paths

SPEC_FILENAME = "category_specs.json"
SPEC_DIR = os.path.join(paths.data_path, "game-art-pipeline")


DEFAULT_SPEC: dict[str, Any] = {
    "version": 1,
    "categories": [
        {
            "id": "character",
            "name": "人物",
            "positive": "角色主体完整，轮廓清晰，姿态自然，服装与道具细节可辨识",
            "negative": "多余肢体，手部畸形，五官错位，肢体截断",
        },
        {
            "id": "scene",
            "name": "场景",
            "positive": "环境层次清楚，透视稳定，前中后景明确，可直接用于游戏背景",
            "negative": "主体缺失，透视错乱，结构混乱，无法用于关卡背景",
        },
        {
            "id": "prop",
            "name": "道具",
            "positive": "单个道具为主，轮廓明确，结构完整，材质信息可读",
            "negative": "多个道具混杂，主体过小，轮廓不清晰，识别困难",
        },
        {
            "id": "monster",
            "name": "怪物",
            "positive": "怪物形体有辨识度，攻击部位清晰，体块结构稳定，适合战斗表现",
            "negative": "形体比例混乱，关键部位缺失，动作意图不明",
        },
        {
            "id": "building",
            "name": "建筑",
            "positive": "建筑结构完整，层级明确，材质与功能区域可辨认，透视可信",
            "negative": "建筑结构塌陷，透视严重错误，细节杂乱",
        },
        {
            "id": "ui_asset",
            "name": "界面素材",
            "positive": "UI 元素边界清晰，对比明确，信息层级分明，易于界面使用",
            "negative": "边界模糊，对比不足，文字样伪影，信息不可读",
        },
        {
            "id": "other",
            "name": "通用",
            "positive": "游戏美术素材，构图完整，主体明确",
            "negative": "",
        },
    ],
}


def spec_path() -> str:
    os.makedirs(SPEC_DIR, exist_ok=True)
    return os.path.join(SPEC_DIR, SPEC_FILENAME)


def load() -> dict[str, Any]:
    p = spec_path()
    if not os.path.isfile(p):
        save(DEFAULT_SPEC.copy())
        return json.loads(json.dumps(DEFAULT_SPEC))
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        save(DEFAULT_SPEC.copy())
        return json.loads(json.dumps(DEFAULT_SPEC))
    cats = data.get("categories")
    if not isinstance(cats, list) or not cats:
        data = json.loads(json.dumps(DEFAULT_SPEC))
        save(data)
        return data
    # Normalize invalid custom entries to avoid "new category" runtime issues.
    seen: set[str] = set()
    norm: list[dict[str, str]] = []
    for i, c in enumerate(cats):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id", "")).strip() or f"custom_{i+1}"
        if cid in seen:
            continue
        seen.add(cid)
        norm.append(
            {
                "id": cid,
                "name": str(c.get("name", cid)).strip() or cid,
                "positive": str(c.get("positive", "")).strip(),
                "negative": str(c.get("negative", "")).strip(),
            }
        )
    if not norm:
        data = json.loads(json.dumps(DEFAULT_SPEC))
    else:
        data["categories"] = norm
    save(data)
    return data


def save(data: dict[str, Any]) -> None:
    p = spec_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_category(data: dict[str, Any], category_id: str) -> dict[str, str] | None:
    for c in data.get("categories", []):
        if c.get("id") == category_id:
            return {
                "id": str(c.get("id", "")),
                "name": str(c.get("name", "")),
                "positive": str(c.get("positive", "")),
                "negative": str(c.get("negative", "")),
            }
    return None


def dropdown_choices(data: dict[str, Any]) -> list[tuple[str, str]]:
    """(显示名, id)"""
    out: list[tuple[str, str]] = []
    for c in data.get("categories", []):
        cid = c.get("id", "")
        name = c.get("name", cid)
        out.append((f"{name}", str(cid)))
    return out


def upsert_category(
    data: dict[str, Any],
    category_id: str,
    name: str,
    positive: str,
    negative: str,
) -> dict[str, Any]:
    cats = data.setdefault("categories", [])
    cid = (category_id or "").strip()
    if not cid:
        cid = new_category_id(data)
    for i, c in enumerate(cats):
        if c.get("id") == cid:
            cats[i] = {
                "id": cid,
                "name": name.strip() or cid,
                "positive": positive.strip(),
                "negative": negative.strip(),
            }
            return data
    cats.append(
        {
            "id": cid,
            "name": name.strip() or cid,
            "positive": positive.strip(),
            "negative": negative.strip(),
        }
    )
    return data


def new_category_id(data: dict[str, Any]) -> str:
    n = 1
    existing = {c.get("id") for c in data.get("categories", [])}
    while True:
        cid = f"custom_{n}"
        if cid not in existing:
            return cid
        n += 1

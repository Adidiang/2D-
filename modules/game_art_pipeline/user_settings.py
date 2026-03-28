"""Local persistent settings for pipeline UI (including API key)."""

from __future__ import annotations

import json
import os
from typing import Any

from modules import paths

SETTINGS_FILENAME = "pipeline_settings.json"
SETTINGS_DIR = os.path.join(paths.data_path, "game-art-pipeline")

DEFAULT_SETTINGS: dict[str, Any] = {
    "qwen_api_key": "",
    "qwen_base_url": "",
    "use_qwen_intent": False,
    "run_qc": True,
    "checkpoint_title": "",
    "style_control": "",
}


def settings_path() -> str:
    os.makedirs(SETTINGS_DIR, exist_ok=True)
    return os.path.join(SETTINGS_DIR, SETTINGS_FILENAME)


def load() -> dict[str, Any]:
    p = settings_path()
    if not os.path.isfile(p):
        return dict(DEFAULT_SETTINGS)
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return dict(DEFAULT_SETTINGS)
    out = dict(DEFAULT_SETTINGS)
    out.update({k: data.get(k, v) for k, v in DEFAULT_SETTINGS.items()})
    return out


def save(data: dict[str, Any]) -> None:
    out = dict(DEFAULT_SETTINGS)
    out.update({k: data.get(k, v) for k, v in DEFAULT_SETTINGS.items()})
    with open(settings_path(), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

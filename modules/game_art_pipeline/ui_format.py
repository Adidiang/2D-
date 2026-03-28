"""Format pipeline results for Gradio text fields."""

from __future__ import annotations

import json
from typing import Any


def format_qc_for_display(qc: dict[str, Any] | None, qc_error: str | None) -> str:
    if qc_error:
        lines = [f"【质检错误】{qc_error}"]
    else:
        lines = []

    if not qc:
        if not lines:
            return "（未运行质检或未配置 API Key）"
        return "\n".join(lines)

    structured = qc.get("structured")
    raw = qc.get("raw") or ""
    if structured:
        lines.append("【结构化结果】")
        lines.append(json.dumps(structured, ensure_ascii=False, indent=2))
    if raw:
        lines.append("【模型原文】")
        lines.append(raw)
    return "\n".join(lines) if lines else raw

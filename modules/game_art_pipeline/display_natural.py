"""中文自然语言展示：发送给 SD 的提示词与质检结果，避免 JSON 括号风格。"""

from __future__ import annotations

from typing import Any


def format_pipeline_report_cn(
    *,
    prompt: str,
    negative_prompt: str,
    output_dir: str,
    qc: dict[str, Any] | None,
    qc_error: str | None,
    rework_count: int = 0,
    round_reports: list[dict[str, Any]] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("一、管理层拼好并发送给生成层的提示词")
    lines.append("")
    lines.append("正向提示词如下。")
    lines.append(prompt.strip() or "无")
    lines.append("")
    lines.append("反向提示词如下。")
    lines.append(negative_prompt.strip() or "无")
    lines.append("")
    lines.append("生成结果已保存到本机目录。")
    lines.append(output_dir)
    lines.append("")
    lines.append("二、质检层评价")
    lines.append("")
    lines.append(f"本次一共返工 {max(0, int(rework_count))} 次。")
    lines.append("")

    if qc_error:
        lines.append("质检未能完成或已跳过，原因如下。")
        lines.append(qc_error)
        return "\n".join(lines)

    if not qc:
        lines.append("本次未运行质检。")
        return "\n".join(lines)

    structured = qc.get("structured")
    raw = (qc.get("raw") or "").strip()

    if isinstance(structured, dict) and structured:
        score = structured.get("score")
        passed = structured.get("pass")
        summary = structured.get("summary")
        prompt_match = structured.get("prompt_match")
        issues = structured.get("issues")
        suggestions = structured.get("suggestions")
        technical = structured.get("technical")

        if score is not None:
            lines.append(f"综合评分约 {score} 分。")
        if passed is not None:
            lines.append("是否达到可直接用于素材入库的最低标准：" + ("是" if passed else "否") + "。")
        if summary:
            lines.append("")
            lines.append("总体评价。")
            lines.append(str(summary))
        if prompt_match:
            lines.append("")
            lines.append("与提示词意图的符合情况。")
            lines.append(str(prompt_match))
        if isinstance(issues, list) and issues:
            lines.append("")
            lines.append("主要问题。")
            for it in issues:
                lines.append("· " + str(it))
        elif issues:
            lines.append("")
            lines.append("主要问题。")
            lines.append(str(issues))
        if isinstance(suggestions, list) and suggestions:
            lines.append("")
            lines.append("修改与重绘建议。")
            for it in suggestions:
                lines.append("· " + str(it))
        elif suggestions:
            lines.append("")
            lines.append("修改与重绘建议。")
            lines.append(str(suggestions))
        if technical:
            lines.append("")
            lines.append("技术与画面质量。")
            lines.append(str(technical))
    elif raw:
        lines.append("质检原文如下。")
        lines.append(raw)
    else:
        lines.append("质检未返回可读内容。")

    if round_reports:
        lines.append("")
        lines.append("三、每一轮质检报告")
        lines.append("")
        for rr in round_reports:
            rid = rr.get("round")
            lines.append(f"第 {rid} 轮。")
            lines.append(f"分辨率档位 {rr.get('stage')}，画布 {rr.get('width')} x {rr.get('height')}。")
            passed = rr.get("pass")
            score = rr.get("score")
            if score is not None:
                lines.append(f"评分 {score} 分。")
            if passed is not None:
                lines.append("结论：" + ("通过。" if passed else "不通过。"))
            if rr.get("summary"):
                lines.append("总结：" + str(rr.get("summary")))
            issues = rr.get("issues")
            if isinstance(issues, list) and issues:
                lines.append("主要问题：")
                for it in issues:
                    lines.append("· " + str(it))
            sugg = rr.get("suggestions")
            if isinstance(sugg, list) and sugg:
                lines.append("建议：")
                for it in sugg:
                    lines.append("· " + str(it))
            if rr.get("qc_error"):
                lines.append("质检异常：" + str(rr.get("qc_error")))
            lines.append("")

    return "\n".join(lines)

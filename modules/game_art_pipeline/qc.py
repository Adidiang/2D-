"""Quality check: multimodal Qwen evaluates prompt + generated image (+ optional reference)."""

from __future__ import annotations

import json
import re
from typing import Any

from modules.game_art_pipeline import config
from modules.game_art_pipeline.qwen_client import chat_completions


def _b64_str(x: str | bytes) -> str:
    if isinstance(x, bytes):
        return x.decode("ascii")
    return x.strip()


QC_SYSTEM = """你是资深游戏美术质检专家。请按“可直接入库”的高标准进行严格审核。
根据用户提供的「生成用提示词」和「生成结果图」（以及可选参考图、种类规范、风格规范）给出专业评估。
必须严格输出一个 JSON 对象（不要 Markdown 代码围栏），字段如下：
{
  "score": 0-100 的整数,
  "pass": true/false,
  "summary": "一两句总评",
  "prompt_match": "画面与提示词意图的符合度说明",
  "issues": ["问题1", "问题2"],
  "suggestions": ["修改提示词或重绘的具体建议1", "建议2"],
  "technical": "构图、清晰度、瑕疵等技术层面简评"
}
评分与通过规则（必须遵守）：
0) 评估优先级（从高到低）：
   - 第一优先：种类规范
   - 第二优先：风格规范
   - 第三优先：参考图（如有）
   - 第四优先：提示词文本一致性
   若高优先级冲突，必须按高优先级判定，并在 issues 中明确写出“违反了哪条种类/风格规范”。
1) 种类规范是“最严格硬门槛”：若不符合种类规范，必须 pass=false（无条件否决）。
2) 在满足种类规范前提下，入库通过门槛：score >= 80 才可 pass=true；否则必须 pass=false。
3) 一票否决项（任一命中必须 pass=false）：
   - 主体不完整或关键部位缺失
   - 明显解剖/结构错误（如手部严重畸形、透视崩坏）
   - 画面模糊到影响可用、主体不可读
   - 与提示词主体或风格明显不符
   - 水印、乱码文本、明显伪影影响交付
4) 若提供了种类规范/风格规范或参考图，必须显式检查三者一致性，违背时必须明确写入 issues。
5) issues 至少给 3 条（若问题不足也要给最关键项）；suggestions 至少给 3 条且必须可执行、可直接用于下一轮重生。
6) summary 和 technical 要偏严格，不要宽松表述。"""


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def run_quality_check(
    *,
    positive_prompt: str,
    negative_prompt: str,
    generated_image_base64: str | bytes,
    reference_image_base64: str | bytes | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    category_standard: str | None = None,
    style_standard: str | None = None,
) -> dict[str, Any]:
    standard_lines: list[str] = []
    if category_standard:
        standard_lines.append(f"【种类规范（作为质检标准）】\n{category_standard.strip()}")
    if style_standard:
        standard_lines.append(f"【风格规范（作为质检标准）】\n{style_standard.strip()}")
    standards = "\n\n".join(standard_lines)

    user_text = (
        f"【正向提示词】\n{positive_prompt}\n\n"
        f"【反向提示词】\n{negative_prompt}\n\n"
        + (f"{standards}\n\n" if standards else "")
        + "请结合下方图片进行评价。"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]

    if reference_image_base64:
        ref = _b64_str(reference_image_base64)
        if not ref.startswith("data:"):
            ref = f"data:image/png;base64,{ref}"
        content.append({"type": "text", "text": "【参考图】（若与生成图风格或主体相关，请对比一致性）"})
        content.append({"type": "image_url", "image_url": {"url": ref}})

    gen = _b64_str(generated_image_base64)
    if not gen.startswith("data:"):
        gen = f"data:image/png;base64,{gen}"
    content.append({"type": "text", "text": "【生成结果图】"})
    content.append({"type": "image_url", "image_url": {"url": gen}})

    messages = [
        {"role": "system", "content": QC_SYSTEM},
        {"role": "user", "content": content},
    ]

    raw = chat_completions(
        messages,
        model=config.PIPELINE_QWEN_VL_MODEL,
        temperature=0.2,
        max_tokens=2048,
        api_key=api_key,
        base_url=base_url,
    )
    parsed = _extract_json_object(raw)
    return {"raw": raw, "structured": parsed}

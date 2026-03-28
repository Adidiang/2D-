"""V1 pipeline core: input → template → SD → optional Qwen QC (shared by API and UI)."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Optional

from modules import paths
from modules.call_queue import queue_lock
from modules.game_art_pipeline import category_specs, config
from modules.game_art_pipeline.display_natural import format_pipeline_report_cn
from modules.game_art_pipeline.intent import expand_user_content
from modules.game_art_pipeline.prompt_builder_v1 import build_generation_plan
from modules.game_art_pipeline.qc import run_quality_check
from modules.game_art_pipeline.qwen_client import QwenClientError, chat_completions
from modules.game_art_pipeline.sd_runner import run_txt2img


def run_v1_pipeline(
    content: str,
    *,
    style_control: str = "",
    category_id: str = "other",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    use_qwen_intent: bool = False,
    run_qc: bool = True,
    reference_image_base64: Optional[str] = None,
    qwen_api_key: Optional[str] = None,
    qwen_base_url: Optional[str] = None,
    checkpoint_title: Optional[str] = None,
) -> dict[str, Any]:
    """
    Returns a dict aligned with GenerateResponse (plain dict for Gradio / JSON).
    Raises ValueError for invalid input; RuntimeError / others from SD.
    """
    task_id = f"game_art_{uuid.uuid4().hex[:12]}"
    out_dir = os.path.join(paths.data_path, "outputs", "game-art-pipeline", task_id)
    os.makedirs(out_dir, exist_ok=True)

    content = (content or "").strip()
    if not content:
        raise ValueError("content is required")

    eff_qwen_key = (qwen_api_key or "").strip() or (config.PIPELINE_QWEN_API_KEY or "").strip()
    eff_qwen_base = (qwen_base_url or "").strip() or (config.PIPELINE_QWEN_BASE_URL or "").strip()
    res_stages = [128, 256, 512, 1024]

    def stage_start_idx(target_w: int, target_h: int) -> int:
        t = max(target_w, target_h)
        idx = 0
        for i, s in enumerate(res_stages):
            if s <= t:
                idx = i
        return idx

    def fit_wh(stage: int, target_w: int, target_h: int) -> tuple[int, int]:
        target_w = max(64, int(target_w))
        target_h = max(64, int(target_h))
        if target_w >= target_h:
            w = stage
            h = max(64, int(stage * target_h / target_w))
        else:
            h = stage
            w = max(64, int(stage * target_w / target_h))
        w = max(64, w - (w % 8))
        h = max(64, h - (h % 8))
        return w, h

    def optimize_keywords_from_qc(
        current_prompt: str,
        *,
        category_std: str,
        style_std: str,
        qc_payload: dict[str, Any] | None,
    ) -> str:
        if not eff_qwen_key:
            return current_prompt
        structured = (qc_payload or {}).get("structured") if isinstance(qc_payload, dict) else None
        raw = (qc_payload or {}).get("raw", "") if isinstance(qc_payload, dict) else ""
        issues = structured.get("issues") if isinstance(structured, dict) else None
        suggestions = structured.get("suggestions") if isinstance(structured, dict) else None
        issues_text = "; ".join([str(x) for x in issues]) if isinstance(issues, list) else str(issues or "")
        suggestions_text = "; ".join([str(x) for x in suggestions]) if isinstance(suggestions, list) else str(suggestions or "")
        system = (
            "你是游戏素材提示词优化助手。"
            "根据质检结果优化提示词，优先满足种类规范，再满足风格控制。"
            "只输出一行可直接用于 Stable Diffusion 的逗号分隔提示词，不要解释。"
        )
        user = (
            f"当前提示词:\n{current_prompt}\n\n"
            f"种类规范（最高优先）:\n{category_std}\n\n"
            f"风格控制:\n{style_std}\n\n"
            f"质检问题:\n{issues_text}\n\n"
            f"质检建议:\n{suggestions_text}\n\n"
            f"质检原文:\n{raw[:1200]}\n\n"
            "请输出优化后的提示词。"
        )
        try:
            out = chat_completions(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                api_key=eff_qwen_key,
                base_url=eff_qwen_base or None,
                model=config.PIPELINE_QWEN_TEXT_MODEL,
                temperature=0.2,
                max_tokens=256,
            ).strip()
            if not out:
                return current_prompt
            return out
        except QwenClientError:
            return current_prompt

    spec_data = category_specs.load()
    cat = category_specs.get_category(spec_data, category_id) or category_specs.get_category(spec_data, "other")
    if not cat:
        cat = {"id": "other", "name": "通用", "positive": "", "negative": ""}

    intent_meta = None
    if use_qwen_intent:
        if not eff_qwen_key:
            raise ValueError("use_qwen_intent 需要填写 Qwen API Key 或环境变量 PIPELINE_QWEN_API_KEY")
        content, intent_meta = expand_user_content(content, api_key=eff_qwen_key, base_url=eff_qwen_base or None)

    # First-pass generation is fully programmatic (no Qwen call).
    first_prompt_content = content
    cat_positive_text = cat.get("positive", "")
    cat_negative_text = cat.get("negative", "")
    style_positive_text = style_control

    max_rounds = 4
    start_idx = stage_start_idx(width, height)
    current_prompt_content = first_prompt_content
    history: list[dict[str, Any]] = []
    round_reports: list[dict[str, Any]] = []
    final_plan = None
    image_b64 = None
    gen_info = ""
    qc_result = None
    qc_error = None

    for i in range(max_rounds):
        # Prefer low resolution: first two rounds keep current stage, later rounds upgrade one level each.
        stage_idx = min(start_idx + max(0, i - 1), len(res_stages) - 1)
        stage = res_stages[stage_idx]
        w, h = fit_wh(stage, width, height)

        plan = build_generation_plan(
            content=current_prompt_content,
            width=w,
            height=h,
            seed=seed,
            category_positive=cat_positive_text,
            category_negative=cat_negative_text,
            category_id=cat.get("id", ""),
            category_name=cat.get("name", ""),
            style_positive=style_positive_text,
            style_negative="",
            style_id="free_text",
            style_name="风格控制输入",
        )
        final_plan = plan

        b64_list, gen_info = run_txt2img(
            plan,
            task_id=f"{task_id}_r{i+1}",
            outpath_samples=out_dir,
            queue_lock=queue_lock,
            checkpoint_title=checkpoint_title,
        )
        image_b64 = b64_list[0] if b64_list else None
        if isinstance(image_b64, bytes):
            image_b64 = image_b64.decode("ascii")

        round_info: dict[str, Any] = {"round": i + 1, "stage": stage, "width": w, "height": h}
        passed = not run_qc
        qc_result = None
        qc_error = None

        if run_qc and image_b64:
            if not eff_qwen_key:
                qc_error = "未设置 Qwen API Key，已跳过质检。可在页面设置栏填写，或设置环境变量 PIPELINE_QWEN_API_KEY。"
            else:
                try:
                    qc_result = run_quality_check(
                        positive_prompt=plan.prompt,
                        negative_prompt=plan.negative_prompt,
                        generated_image_base64=image_b64,
                        reference_image_base64=reference_image_base64,
                        api_key=eff_qwen_key,
                        base_url=eff_qwen_base or None,
                        category_standard=f"{cat.get('name', '种类')}: {cat.get('positive', '')}；避免 {cat.get('negative', '')}",
                        style_standard=f"风格控制输入: {style_control}",
                    )
                except QwenClientError as e:
                    qc_error = str(e)

            if qc_result and isinstance(qc_result.get("structured"), dict):
                s = qc_result["structured"]
                pass_value = s.get("pass")
                if isinstance(pass_value, bool):
                    passed = pass_value
                elif isinstance(pass_value, str):
                    passed = pass_value.strip().lower() in ("true", "1", "yes", "pass")
                else:
                    passed = False
                round_info["score"] = s.get("score")
                round_reports.append(
                    {
                        "round": i + 1,
                        "stage": stage,
                        "width": w,
                        "height": h,
                        "pass": passed,
                        "score": s.get("score"),
                        "summary": s.get("summary"),
                        "issues": s.get("issues"),
                        "suggestions": s.get("suggestions"),
                    }
                )
            elif qc_error:
                passed = False
                round_reports.append(
                    {
                        "round": i + 1,
                        "stage": stage,
                        "width": w,
                        "height": h,
                        "pass": False,
                        "qc_error": qc_error,
                    }
                )
            else:
                passed = False
                round_reports.append(
                    {
                        "round": i + 1,
                        "stage": stage,
                        "width": w,
                        "height": h,
                        "pass": False,
                        "qc_error": "质检未返回可判定的 structured 结果。",
                    }
                )
        history.append(round_info)

        if not run_qc:
            break
        if passed:
            break
        if i < max_rounds - 1:
            current_prompt_content = optimize_keywords_from_qc(
                plan.prompt,
                category_std=f"{cat.get('name', '种类')}: {cat_positive_text}; avoid {cat_negative_text}",
                style_std=style_positive_text,
                qc_payload=qc_result,
            )

    if qc_result:
        qc_path = os.path.join(out_dir, "qc.json")
        with open(qc_path, "w", encoding="utf-8") as f:
            json.dump(qc_result, f, ensure_ascii=False, indent=2)

    meta_path = os.path.join(out_dir, "task_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "task_id": task_id,
                "content_resolved": content,
                "content_resolved_en": "",
                "style_control": style_control,
                "category_id": cat.get("id"),
                "category_name": cat.get("name"),
                "checkpoint_title": checkpoint_title,
                "plan": {
                    "prompt": (final_plan.prompt if final_plan else ""),
                    "negative_prompt": (final_plan.negative_prompt if final_plan else ""),
                    "width": (final_plan.width if final_plan else width),
                    "height": (final_plan.height if final_plan else height),
                    "steps": (final_plan.steps if final_plan else 28),
                    "cfg_scale": (final_plan.cfg_scale if final_plan else 7.0),
                    "sampler_name": (final_plan.sampler_name if final_plan else "DPM++ 2M Karras"),
                    "seed": (final_plan.seed if final_plan else seed),
                    "extra": (final_plan.extra if final_plan else {}),
                },
                "retry_policy": {"max_rounds": max_rounds, "resolution_stages": res_stages},
                "round_history": history,
                "use_qwen_intent": use_qwen_intent,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    report_cn = format_pipeline_report_cn(
        prompt=(final_plan.prompt if final_plan else ""),
        negative_prompt=(final_plan.negative_prompt if final_plan else ""),
        output_dir=out_dir,
        qc=qc_result,
        qc_error=qc_error,
        rework_count=max(0, len(history) - 1),
        round_reports=round_reports,
    )
    report_path = os.path.join(out_dir, "生成报告.txt")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_cn)
    except OSError:
        pass

    return {
        "task_id": task_id,
        "content_resolved": content,
        "plan_extra": (final_plan.extra if final_plan else {}),
        "prompt": (final_plan.prompt if final_plan else ""),
        "negative_prompt": (final_plan.negative_prompt if final_plan else ""),
        "sd_parameters": {
            "width": (final_plan.width if final_plan else width),
            "height": (final_plan.height if final_plan else height),
            "steps": (final_plan.steps if final_plan else 28),
            "cfg_scale": (final_plan.cfg_scale if final_plan else 7.0),
            "sampler_name": (final_plan.sampler_name if final_plan else "DPM++ 2M Karras"),
            "seed": (final_plan.seed if final_plan else seed),
        },
        "image_base64": image_b64,
        "output_dir": out_dir,
        "generation_info": gen_info,
        "qc": qc_result,
        "qc_error": qc_error,
        "intent_qwen": intent_meta,
        "report_cn": report_cn,
    }

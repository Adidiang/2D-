"""HTTP API for game art pipeline (management → SD → Qwen QC)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from modules.game_art_pipeline.runner import run_v1_pipeline

router = APIRouter(prefix="/game-pipeline/v1", tags=["game-art-pipeline"])


class GenerateRequest(BaseModel):
    content: str = Field(..., description="Very short description, e.g. 一个小女孩")
    style_control: str = Field("", description="Free style control text; appended to prompt.")
    category_id: str = Field(
        "other",
        description="Kind id from category_specs.json (e.g. character, scene, prop, other).",
    )
    width: int = 512
    height: int = 512
    seed: int = -1
    use_qwen_intent: bool = Field(
        False,
        description="If true, call Qwen text API to enrich content before V1 template (needs PIPELINE_QWEN_API_KEY).",
    )
    run_qc: bool = Field(True, description="Run Qwen-VL quality check after generation")
    reference_image_base64: Optional[str] = Field(
        None,
        description="Optional reference image as raw base64 or data URL; passed to QC only.",
    )
    qwen_api_key: Optional[str] = Field(
        None,
        description="Optional override; default is env PIPELINE_QWEN_API_KEY. Prefer env in production.",
    )
    qwen_base_url: Optional[str] = Field(
        None,
        description="Optional OpenAI-compatible base URL override.",
    )
    checkpoint_title: Optional[str] = Field(
        None,
        description="Optional checkpoint title to load before generate; omit to keep current model.",
    )


class GenerateResponse(BaseModel):
    task_id: str
    content_resolved: str
    plan_extra: dict[str, Any]
    prompt: str
    negative_prompt: str
    sd_parameters: dict[str, Any]
    image_base64: Optional[str]
    output_dir: str
    generation_info: str
    qc: Optional[dict[str, Any]] = None
    qc_error: Optional[str] = None
    intent_qwen: Optional[dict[str, Any]] = None
    report_cn: Optional[str] = None


@router.post("/generate", response_model=GenerateResponse)
def pipeline_generate(body: GenerateRequest):
    try:
        data = run_v1_pipeline(
            body.content,
            style_control=body.style_control,
            category_id=body.category_id,
            width=body.width,
            height=body.height,
            seed=body.seed,
            use_qwen_intent=body.use_qwen_intent,
            run_qc=body.run_qc,
            reference_image_base64=body.reference_image_base64,
            qwen_api_key=body.qwen_api_key,
            qwen_base_url=body.qwen_base_url,
            checkpoint_title=body.checkpoint_title,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        err = str(e)
        if "Sampler not found" in err or "未找到模型" in err:
            raise HTTPException(status_code=400, detail=err) from e
        raise HTTPException(status_code=500, detail=err) from e

    return GenerateResponse(**data)


def register(app):
    app.include_router(router)

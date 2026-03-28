"""In-process txt2img using the same queue lock as the WebUI (avoids HTTP self-deadlock)."""

from __future__ import annotations

from contextlib import closing

import gradio as gr

import modules.shared as shared
from modules import scripts, sd_models, sd_samplers
from modules.api import models
from modules.api.api import encode_pil_to_base64, validate_sampler_name
from modules.processing import StableDiffusionProcessingTxt2Img, process_images
from modules.progress import add_task_to_queue, finish_task, start_task
from modules.shared import opts

from modules.game_art_pipeline.prompt_builder_v1 import GenerationPlan

_cached_txt2img_script_args: list | None = None


def _ensure_txt2img_scripts():
    script_runner = scripts.scripts_txt2img
    if not script_runner.scripts:
        from modules import ui as ui_module

        ui_module.create_ui()
    if not script_runner.scripts:
        script_runner.initialize_scripts(False)
    return script_runner


def _init_default_script_args(script_runner) -> list:
    last_arg_index = 1
    for script in script_runner.scripts:
        if last_arg_index < script.args_to:
            last_arg_index = script.args_to
    script_args = [None] * last_arg_index
    script_args[0] = 0
    with gr.Blocks():
        for script in script_runner.scripts:
            if script.ui(script.is_img2img):
                ui_default_values = []
                for elem in script.ui(script.is_img2img):
                    ui_default_values.append(elem.value)
                script_args[script.args_from : script.args_to] = ui_default_values
    return script_args


def get_txt2img_script_args() -> list:
    global _cached_txt2img_script_args
    if _cached_txt2img_script_args is None:
        runner = _ensure_txt2img_scripts()
        _cached_txt2img_script_args = _init_default_script_args(runner)
    return _cached_txt2img_script_args.copy()


def run_txt2img(
    plan: GenerationPlan,
    *,
    task_id: str,
    outpath_samples: str,
    queue_lock,
    checkpoint_title: str | None = None,
) -> tuple[list[str], str]:

    script_runner = _ensure_txt2img_scripts()
    sampler, scheduler = sd_samplers.get_sampler_and_scheduler(plan.sampler_name, None)
    sampler_name = validate_sampler_name(sampler)

    txt2imgreq = models.StableDiffusionTxt2ImgProcessingAPI(
        prompt=plan.prompt,
        negative_prompt=plan.negative_prompt,
        width=plan.width,
        height=plan.height,
        steps=plan.steps,
        cfg_scale=plan.cfg_scale,
        sampler_name=sampler_name,
        seed=plan.seed,
        save_images=True,
        send_images=True,
        force_task_id=task_id,
    )

    populate = txt2imgreq.copy(
        update={
            "do_not_save_samples": not txt2imgreq.save_images,
            "do_not_save_grid": not txt2imgreq.save_images,
        }
    )
    if populate.sampler_name:
        populate.sampler_index = None
    if not populate.scheduler and scheduler != "Automatic":
        populate.scheduler = scheduler

    args = vars(populate)
    args.pop("script_name", None)
    args.pop("script_args", None)
    args.pop("alwayson_scripts", None)
    args.pop("infotext", None)

    script_args = get_txt2img_script_args()
    send_images = args.pop("send_images", True)
    args.pop("save_images", None)

    add_task_to_queue(task_id)

    with queue_lock:
        if checkpoint_title and str(checkpoint_title).strip():
            info = sd_models.get_closet_checkpoint_match(str(checkpoint_title).strip())
            if not info:
                raise RuntimeError(f"未找到模型：{checkpoint_title}")
            sd_models.reload_model_weights(shared.sd_model, info=info)
        if shared.sd_model is None:
            raise RuntimeError("未加载 Stable Diffusion 模型，请在设置中选择模型或于主界面先加载模型。")

        with closing(StableDiffusionProcessingTxt2Img(sd_model=shared.sd_model, **args)) as p:
            p.is_api = True
            p.scripts = script_runner
            p.outpath_grids = outpath_samples
            p.outpath_samples = outpath_samples
            try:
                shared.state.begin(job="scripts_txt2img")
                start_task(task_id)
                p.script_args = tuple(script_args)
                processed = process_images(p)
                finish_task(task_id)
            finally:
                shared.state.end()
                shared.total_tqdm.clear()

    b64images = list(map(encode_pil_to_base64, processed.images)) if send_images else []
    info = processed.js()
    return b64images, info

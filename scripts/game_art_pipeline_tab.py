"""
游戏素材管线：主区生成与预览，右侧可折叠设置（模型、API、分类规范编辑）。
"""

from __future__ import annotations

import base64
import io
import json
import os
import traceback
import urllib.error
import urllib.request

import gradio as gr
from PIL import Image

import modules.shared as shared
from modules import devices, script_callbacks
from modules.game_art_pipeline import category_specs, user_settings
from modules.game_art_pipeline.runner import run_v1_pipeline
from modules.sd_models import checkpoint_tiles, list_models


def _pil_to_b64_png(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_pil(b64: str | bytes | None):
    if not b64:
        return None
    if isinstance(b64, bytes):
        raw = b64.decode("ascii").strip()
    else:
        raw = b64.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


def _webui_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _animatediff_model_choices():
    root = _webui_root()
    model_dir = os.path.join(root, "extensions", "sd-webui-animatediff", "model")
    if not os.path.isdir(model_dir):
        return []
    out = []
    for name in sorted(os.listdir(model_dir)):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p) and name.lower().endswith((".safetensors", ".ckpt", ".pt", ".pth")) and name != ".gitkeep":
            out.append(name)
    return out


def _refresh_animatediff_models(current_value: str):
    choices = _animatediff_model_choices()
    value = current_value if current_value in choices else (choices[0] if choices else None)
    return gr.Dropdown.update(choices=choices, value=value)


def _animatediff_status_text():
    root = _webui_root()
    ext_dir = os.path.join(root, "extensions", "sd-webui-animatediff")
    mm_path = os.path.join(ext_dir, "model", "mm_sdxl_v10_beta.safetensors")
    sdxl_path = os.path.join(root, "models", "Stable-diffusion", "sd_xl_base_1.0.safetensors")
    output_dir = os.path.join(root, "outputs", "txt2img-images")
    ext_ok = os.path.isdir(ext_dir)
    mm_ok = os.path.isfile(mm_path)
    sdxl_ok = os.path.isfile(sdxl_path)

    lines = [
        "AnimateDiff 扩展集成状态：",
        f"- 扩展目录：{'已安装' if ext_ok else '缺失'}",
        f"- SDXL Motion Module：{'已就绪' if mm_ok else '缺失'}",
        f"- SDXL 基础模型：{'已就绪' if sdxl_ok else '缺失'}",
        "",
        "使用方式（走 sd-webui-animatediff 扩展，不再依赖独立脚本）：",
        "1) 在 WebUI 顶部切到 txt2img，加载 sd_xl_base_1.0.safetensors。",
        "2) 打开 AnimateDiff 面板，Motion Module 选择 mm_sdxl_v10_beta.safetensors。",
        "3) 在 txt2img 里按你需要设置宽高、步数、CFG、采样器后点击生成。",
        f"4) 结果会写入：{output_dir}",
        "",
        "说明：本页仅做素材管线聚合与状态检查；动画生成功能由扩展原生面板执行，更稳定。",
    ]
    return "\n".join(lines)


def _run_animatediff_from_tab(
    prompt: str,
    negative: str,
    first_frame: Image.Image | None,
    denoising_strength: float,
    frames: float,
    fps: float,
    width: float,
    height: float,
    steps: float,
    cfg: float,
    seed: float,
    motion_model: str,
):
    prompt = (prompt or "").strip()
    if not prompt:
        return "请先输入动作提示词。", None

    choices = _animatediff_model_choices()
    if not choices:
        return "未找到 AnimateDiff motion module，请先确认扩展模型目录中有 .safetensors 文件。", None
    motion_model = (motion_model or "").strip()
    if motion_model not in choices:
        motion_model = choices[0]

    use_i2i = first_frame is not None
    api_suffix = f"/sdapi/v1/{'img2img' if use_i2i else 'txt2img'}"
    probe_suffix = "/sdapi/v1/options"

    host_opt = getattr(shared.cmd_opts, "server_name", None) or "127.0.0.1"
    if host_opt in ("0.0.0.0", "::", "::0"):
        host_opt = "127.0.0.1"
    hosts = []
    for h in [host_opt, "127.0.0.1", "localhost"]:
        if h and h not in hosts:
            hosts.append(h)

    ports = []
    cmd_port = getattr(shared.cmd_opts, "port", None)
    if cmd_port:
        ports.append(int(cmd_port))
    demo_port = getattr(getattr(shared, "demo", None), "server_port", None)
    if demo_port:
        dp = int(demo_port)
        if dp not in ports:
            ports.append(dp)
    if 7860 not in ports:
        ports.append(7860)

    subpath = (getattr(shared.cmd_opts, "subpath", None) or "").strip().strip("/")
    path_prefixes = [""]
    if subpath:
        path_prefixes = [f"/{subpath}", ""]

    api_url = None
    last_probe_error = "unknown"
    for h in hosts:
        for p in ports:
            for prefix in path_prefixes:
                probe_url = f"http://{h}:{p}{prefix}{probe_suffix}"
                try:
                    with urllib.request.urlopen(probe_url, timeout=6):
                        api_url = f"http://{h}:{p}{prefix}{api_suffix}"
                        break
                except Exception as e:
                    last_probe_error = str(e)
            if api_url:
                break
        if api_url:
            break

    if not api_url:
        return (
            "未找到可用 SD API 地址（自动探测失败）。\n"
            "请确认 WebUI 已开启且已加载完整界面，然后重试。\n"
            f"最后探测错误：{last_probe_error}"
        ), None

    ad_params = {
        "model": motion_model,
        "enable": True,
        "video_length": int(frames),
        "fps": int(fps),
        "loop_number": 0,
        "closed_loop": "R-P",
        "batch_size": min(int(frames), 16),
        "stride": 1,
        "overlap": -1,
        "format": ["GIF", "PNG"],
        "interp": "Off",
        "interp_x": 10,
        "video_source": None,
        "video_path": "",
        "mask_path": "",
        "freeinit_enable": False,
        "freeinit_filter": "butterworth",
        "freeinit_ds": 0.25,
        "freeinit_dt": 0.25,
        "freeinit_iters": 3,
    }
    payload = {
        "prompt": prompt,
        "negative_prompt": (negative or "").strip(),
        "steps": int(steps),
        "cfg_scale": float(cfg),
        "width": int(width),
        "height": int(height),
        "seed": int(seed),
        "batch_size": 1,
        "n_iter": 1,
        "save_images": True,
        "alwayson_scripts": {
            "AnimateDiff": {
                "args": [ad_params],
            }
        },
        # Improve numerical stability for SDXL/AnimateDiff on 8GB cards.
        "override_settings": {
            "upcast_attn": True,
        },
    }
    if use_i2i:
        payload["init_images"] = [_pil_to_b64_png(first_frame)]
        payload["denoising_strength"] = float(denoising_strength)

    def _post_json(url: str, data_obj: dict):
        req = urllib.request.Request(
            url,
            data=json.dumps(data_obj).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3600) as resp:
            return resp.read().decode("utf-8", errors="replace")

    used_nan_fallback = False
    try:
        body = _post_json(api_url, payload)
    except urllib.error.HTTPError as e:
        details = ""
        try:
            details = e.read().decode("utf-8", errors="replace")
        except Exception:
            details = str(e)

        is_nan = "NansException" in details or "tensor with NaNs" in details
        if is_nan:
            # One automatic retry with safer numeric settings.
            retry_payload = dict(payload)
            retry_payload["cfg_scale"] = min(float(payload.get("cfg_scale", 6.0)), 5.0)
            retry_payload["steps"] = min(max(int(payload.get("steps", 12)), 8), 10)
            retry_payload["sampler_name"] = "DPM++ 2M Karras"
            retry_payload["override_settings"] = {
                **(payload.get("override_settings") or {}),
                "upcast_attn": True,
            }
            if use_i2i:
                retry_payload["denoising_strength"] = min(float(retry_payload.get("denoising_strength", 0.45)), 0.35)
            try:
                body = _post_json(api_url, retry_payload)
                used_nan_fallback = True
            except urllib.error.HTTPError as e2:
                details2 = ""
                try:
                    details2 = e2.read().decode("utf-8", errors="replace")
                except Exception:
                    details2 = str(e2)
                return (
                    f"AnimateDiff 请求失败（HTTP {e2.code}，已自动重试稳态参数仍失败）：\n"
                    f"{details2[:5000]}"
                ), None
            except Exception as e2:
                return f"AnimateDiff 请求失败（已自动重试稳态参数）：{e2}", None
        else:
            return f"AnimateDiff 请求失败（HTTP {e.code}）：\n{details[:5000]}", None
    except Exception as e:
        return f"AnimateDiff 请求失败：{e}", None

    try:
        data = json.loads(body)
    except Exception:
        return f"AnimateDiff 返回解析失败：\n{body[:3000]}", None

    images = data.get("images") or []
    if not images:
        return "请求已完成，但 API 未返回预览图。请到 outputs/txt2img-images 查看生成结果。", None

    preview = _b64_to_pil(images[0])
    status = (
        "AnimateDiff 生成完成。\n"
        f"模式：{'首帧导入（img2img）' if use_i2i else '文生动画（txt2img）'}\n"
        f"稳态重试：{'已触发（NaN 自动修复）' if used_nan_fallback else '未触发'}\n"
        f"motion module：{motion_model}\n"
        f"帧数/FPS：{int(frames)}/{int(fps)}\n"
        "输出目录：outputs/txt2img-images（含 GIF/PNG，具体由扩展参数决定）"
    )
    return status, preview


def _checkpoint_list():
    try:
        list_models()
        t = checkpoint_tiles()
        return t if t else ["（未扫描到模型文件）"]
    except Exception:
        return ["（加载模型列表失败）"]


def _safe_checkpoint_value():
    ckpts = _checkpoint_list()
    cur = getattr(shared.opts, "sd_model_checkpoint", None)
    if cur and cur in ckpts:
        return cur
    return ckpts[0] if ckpts else None


def _category_choices():
    data = category_specs.load()
    ch = category_specs.dropdown_choices(data)
    return ch if ch else [("通用", "other")]


def _fill_editor(cat_id: str):
    data = category_specs.load()
    c = category_specs.get_category(data, cat_id)
    if not c:
        return "", "", ""
    return c.get("name", ""), c.get("positive", ""), c.get("negative", "")


def _save_category(cat_id: str, name: str, pos: str, neg: str):
    data = category_specs.load()
    category_specs.upsert_category(data, cat_id, name, pos, neg)
    category_specs.save(data)
    ch = _category_choices()
    return (
        gr.Dropdown.update(choices=ch, value=cat_id),
        gr.Dropdown.update(choices=ch, value=cat_id),
        "已保存当前分类规范。",
    )


def _new_category():
    data = category_specs.load()
    cid = category_specs.new_category_id(data)
    category_specs.upsert_category(data, cid, "新分类", "", "")
    category_specs.save(data)
    ch = _category_choices()
    return (
        gr.Dropdown.update(choices=ch, value=cid),
        gr.Dropdown.update(choices=ch, value=cid),
        "新分类",
        "",
        "",
        "已新建分类，请填写正向与反向规范后点「保存此种类」。",
    )


def _run_pipeline_ui(
    content: str,
    category_id: str,
    style_control: str,
    width: float,
    height: float,
    seed: float,
    use_qwen_intent: bool,
    run_qc: bool,
    qwen_api_key: str,
    qwen_base_url: str,
    checkpoint_title: str,
    ref_image: Image.Image | None,
):
    ref_b64 = _pil_to_b64_png(ref_image)
    key = (qwen_api_key or "").strip() or None
    base = (qwen_base_url or "").strip() or None
    ckpt = (checkpoint_title or "").strip() or None
    if ckpt and ("（" in ckpt or "未扫描" in ckpt or "失败" in ckpt):
        ckpt = None

    user_settings.save(
        {
            "qwen_api_key": key or "",
            "qwen_base_url": base or "",
            "use_qwen_intent": bool(use_qwen_intent),
            "run_qc": bool(run_qc),
            "checkpoint_title": ckpt or "",
            "style_control": (style_control or "").strip(),
        }
    )

    try:
        data = run_v1_pipeline(
            content,
            style_control=style_control,
            category_id=category_id or "other",
            width=int(width),
            height=int(height),
            seed=int(seed),
            use_qwen_intent=use_qwen_intent,
            run_qc=run_qc,
            reference_image_base64=ref_b64,
            qwen_api_key=key,
            qwen_base_url=base,
            checkpoint_title=ckpt,
        )
    except Exception as e:
        tb = traceback.format_exc()
        err_report = (
            "生成过程出错。\n\n"
            f"{e}\n\n"
            "若与模型有关，请在右侧设置栏选择正确的模型，或先在主界面 txt2img 中成功加载过一次模型。\n\n"
            f"{tb}"
        )
        return None, err_report
    finally:
        devices.torch_gc()

    img = _b64_to_pil(data.get("image_base64"))
    report = data.get("report_cn") or ""
    return img, report


def _save_basic_settings(
    qwen_api_key: str,
    qwen_base_url: str,
    use_qwen_intent: bool,
    run_qc: bool,
    checkpoint_title: str,
    style_control: str,
):
    ckpt = (checkpoint_title or "").strip()
    if ckpt and ("（" in ckpt or "未扫描" in ckpt or "失败" in ckpt):
        ckpt = ""
    user_settings.save(
        {
            "qwen_api_key": (qwen_api_key or "").strip(),
            "qwen_base_url": (qwen_base_url or "").strip(),
            "use_qwen_intent": bool(use_qwen_intent),
            "run_qc": bool(run_qc),
            "checkpoint_title": ckpt,
            "style_control": (style_control or "").strip(),
        }
    )
    return "已保存基础设置（含 API Key、风格控制、模型与开关）。"


def _page_init():
    try:
        ch = _category_choices()
        v = ch[0][1] if ch else "other"
        ckpts = _checkpoint_list()
        cur = _safe_checkpoint_value()
        if cur is not None and cur not in ckpts:
            cur = ckpts[0] if ckpts else None
        n, p, neg = _fill_editor(v)
        return (
            gr.Dropdown.update(choices=ch, value=v),
            gr.Dropdown.update(choices=ch, value=v),
            gr.Dropdown.update(choices=ckpts, value=cur),
            n,
            p,
            neg,
        )
    except Exception:
        traceback.print_exc()
        ch = [("通用", "other")]
        ckpts = _checkpoint_list()
        cur = ckpts[0] if ckpts else None
        return (
            gr.Dropdown.update(choices=ch, value="other"),
            gr.Dropdown.update(choices=ch, value="other"),
            gr.Dropdown.update(choices=ckpts, value=cur),
            "",
            "",
            "",
        )


def game_art_pipeline_tabs():
    ui_cfg = user_settings.load()
    try:
        _init_name, _init_pos, _init_neg = _fill_editor("other")
    except Exception:
        traceback.print_exc()
        _init_name, _init_pos, _init_neg = "", "", ""

    with gr.Blocks(analytics_enabled=False) as game_art_ui:
        gr.Markdown(
            "### 游戏素材管线\n"
            "左侧填写需求并选择生成对象种类，生成后在同页预览图片并查看中文报告。右侧可展开「设置」以选择模型、填写 API、编辑各类附加规范。\n"
            "若整页无法点击，请完全关闭 WebUI 后重新启动；本标签已不再依赖「页面加载时」的后台请求，以减少卡死。"
        )
        with gr.Row():
            with gr.Column(scale=3):
                content = gr.Textbox(
                    label="关键词或简短描述",
                    lines=2,
                    placeholder="例如：穿红裙的小女孩站在树下",
                    elem_id="game_art_content",
                )
                category_main = gr.Dropdown(
                    label="生成对象种类",
                    choices=_category_choices(),
                    value="other",
                    elem_id="game_art_category",
                )
                style_control = gr.Textbox(
                    label="风格控制（自由输入）",
                    lines=2,
                    placeholder="例如：anime cel shading, clean lineart, vivid color contrast",
                    value=ui_cfg.get("style_control", ""),
                )
                with gr.Row():
                    width = gr.Slider(label="宽", minimum=256, maximum=1024, step=64, value=512)
                    height = gr.Slider(label="高", minimum=256, maximum=1024, step=64, value=512)
                seed = gr.Number(label="种子（负数为随机）", value=-1, precision=0)
                ref_image = gr.Image(label="参考图（可选，仅质检对比）", type="pil", source="upload")
                run_btn = gr.Button("生成并评价", variant="primary", elem_id="game_art_run")
                out_image = gr.Image(label="生成预览（同时已写入 outputs 目录）", type="pil", elem_id="game_art_output")
                report_cn = gr.Textbox(label="提示词与质检报告", lines=22, elem_id="game_art_report")

                with gr.Accordion("AnimateDiff（已接入本页）", open=False):
                    gr.Markdown("这里可直接调用 `sd-webui-animatediff` 生成动画（使用当前 WebUI 模型与扩展）。")
                    anim_prompt = gr.Textbox(
                        label="动作提示词",
                        lines=2,
                        value="2d game character, idle breathing, subtle motion, subtle hair movement",
                    )
                    anim_negative = gr.Textbox(label="反向提示词", lines=1, value="blurry, deformed, extra limbs")
                    anim_first_frame = gr.Image(label="动画首帧（可选，上传后走 img2img）", type="pil", source="upload")
                    anim_denoise = gr.Slider(label="首帧重绘强度（仅首帧模式）", minimum=0.15, maximum=0.85, step=0.05, value=0.45)
                    with gr.Row():
                        anim_frames = gr.Slider(label="帧数", minimum=8, maximum=32, step=1, value=16)
                        anim_fps = gr.Slider(label="FPS", minimum=6, maximum=24, step=1, value=8)
                    with gr.Row():
                        anim_w = gr.Slider(label="宽", minimum=512, maximum=1024, step=64, value=512)
                        anim_h = gr.Slider(label="高", minimum=512, maximum=1024, step=64, value=512)
                    with gr.Row():
                        anim_steps = gr.Slider(label="步数", minimum=6, maximum=30, step=1, value=12)
                        anim_cfg = gr.Slider(label="CFG", minimum=1.0, maximum=12.0, step=0.5, value=6.0)
                    anim_seed = gr.Number(label="动画种子（-1 随机）", value=-1, precision=0)
                    with gr.Row():
                        anim_model = gr.Dropdown(
                            label="Motion Module",
                            choices=_animatediff_model_choices(),
                            value="mm_sdxl_v10_beta.safetensors",
                        )
                        anim_refresh_model = gr.Button("刷新模型列表")
                    with gr.Row():
                        anim_status_btn = gr.Button("检查 AnimateDiff 环境", variant="secondary")
                        anim_run_btn = gr.Button("生成动画（本页）", variant="primary")
                    anim_status = gr.Textbox(label="AnimateDiff 状态", lines=8)
                    anim_preview = gr.Image(label="动画预览（首帧）", type="pil")

            with gr.Column(scale=2):
                with gr.Accordion("游戏素材管线设置", open=False, elem_id="game_art_settings"):
                    checkpoint_dd = gr.Dropdown(
                        label="生成使用的模型",
                        choices=_checkpoint_list(),
                        value=ui_cfg.get("checkpoint_title") or _safe_checkpoint_value(),
                    )
                    qwen_api_key = gr.Textbox(
                        label="Qwen API Key",
                        type="password",
                        placeholder="与百炼或兼容网关的密钥，不填则用环境变量",
                        lines=1,
                        value=ui_cfg.get("qwen_api_key", ""),
                    )
                    qwen_base_url = gr.Textbox(
                        label="Qwen API 地址（可选）",
                        placeholder="默认 DashScope 兼容地址，可改自建网关",
                        lines=1,
                        value=ui_cfg.get("qwen_base_url", ""),
                    )
                    use_qwen_intent = gr.Checkbox(label="用 Qwen 扩写短句", value=bool(ui_cfg.get("use_qwen_intent", False)))
                    run_qc = gr.Checkbox(label="生成后质检", value=bool(ui_cfg.get("run_qc", True)))
                    btn_save_settings = gr.Button("保存基础设置")
                    settings_status = gr.Textbox(label="设置保存状态", lines=1, interactive=False)
                    gr.Markdown("---\n**分类与规范**（附加到发给 SD 的提示词；可增改种类）")
                    edit_cat = gr.Dropdown(label="编辑哪个种类", choices=_category_choices(), value="other")
                    cat_name = gr.Textbox(label="种类显示名称", lines=1, value=_init_name)
                    cat_pos = gr.Textbox(label="正向附加规范", lines=3, placeholder="会拼进正向提示词，可用中文描述要求", value=_init_pos)
                    cat_neg = gr.Textbox(label="反向附加规范", lines=2, placeholder="会拼进反向提示词", value=_init_neg)
                    with gr.Row():
                        btn_save_cat = gr.Button("保存此种类")
                        btn_new_cat = gr.Button("新建种类")
                    cat_status = gr.Textbox(label="保存状态", lines=1, interactive=False)
                    btn_refresh_specs = gr.Button("重新加载种类列表")

        edit_cat.change(fn=_fill_editor, inputs=[edit_cat], outputs=[cat_name, cat_pos, cat_neg])

        btn_save_cat.click(
            fn=_save_category,
            inputs=[edit_cat, cat_name, cat_pos, cat_neg],
            outputs=[category_main, edit_cat, cat_status],
        )

        btn_new_cat.click(
            fn=_new_category,
            inputs=[],
            outputs=[category_main, edit_cat, cat_name, cat_pos, cat_neg, cat_status],
        )

        btn_refresh_specs.click(
            fn=_page_init,
            inputs=[],
            outputs=[category_main, edit_cat, checkpoint_dd, cat_name, cat_pos, cat_neg],
        )

        btn_save_settings.click(
            fn=_save_basic_settings,
            inputs=[qwen_api_key, qwen_base_url, use_qwen_intent, run_qc, checkpoint_dd, style_control],
            outputs=[settings_status],
        )

        run_btn.click(
            fn=_run_pipeline_ui,
            inputs=[
                content,
                category_main,
                style_control,
                width,
                height,
                seed,
                use_qwen_intent,
                run_qc,
                qwen_api_key,
                qwen_base_url,
                checkpoint_dd,
                ref_image,
            ],
            outputs=[out_image, report_cn],
        )

        anim_refresh_model.click(
            fn=_refresh_animatediff_models,
            inputs=[anim_model],
            outputs=[anim_model],
        )

        anim_status_btn.click(
            fn=_animatediff_status_text,
            inputs=[],
            outputs=[anim_status],
        )

        anim_run_btn.click(
            fn=_run_animatediff_from_tab,
            inputs=[
                anim_prompt,
                anim_negative,
                anim_first_frame,
                anim_denoise,
                anim_frames,
                anim_fps,
                anim_w,
                anim_h,
                anim_steps,
                anim_cfg,
                anim_seed,
                anim_model,
            ],
            outputs=[anim_status, anim_preview],
        )

    return [(game_art_ui, "游戏素材管线", "game_art_pipeline")]


script_callbacks.on_ui_tabs(game_art_pipeline_tabs, name="game_art_pipeline_v1")

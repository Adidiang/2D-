"""Environment-driven settings for Qwen (OpenAI-compatible) API."""

import os


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is not None and v.strip() != "":
        return v.strip()
    return default


# 阿里云百炼 OpenAI 兼容接口，控制台与示例见：
# https://bailian.console.aliyun.com/ （模型市场可查看 qwen3.5-plus 等）
PIPELINE_QWEN_BASE_URL = _env(
    "PIPELINE_QWEN_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
PIPELINE_QWEN_API_KEY = _env("PIPELINE_QWEN_API_KEY")
# 短句扩写等纯文本调用；默认与百炼模型名 qwen3.5-plus 对齐。
PIPELINE_QWEN_TEXT_MODEL = _env("PIPELINE_QWEN_TEXT_MODEL", "qwen3.5-plus")
# 质检默认模型（可按百炼控制台示例调整）。
PIPELINE_QWEN_VL_MODEL = _env("PIPELINE_QWEN_VL_MODEL", "qwen3.5-plus")
# 若为 1，httpx 会读取系统 HTTP_PROXY（需走公司代理访问外网时开启）；默认 0 直连，避免本机代理未开却拒绝连接。
PIPELINE_QWEN_TRUST_ENV = _env("PIPELINE_QWEN_TRUST_ENV", "0")

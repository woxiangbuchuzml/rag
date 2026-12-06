# -*- coding: utf-8 -*-
"""模型提供方工厂：懒加载 + 厂商无关。

三条约束
--------
1. **导入本模块不产生任何副作用**：不读 key、不加载模型、不导入厂商 SDK。
2. 第一次调用 `get_llm()` / `get_embed_model()` 时才创建客户端，并缓存。
3. 所有参数来自 `config.py`，业务代码不直接读环境变量。

因此"只跑检索/建库"的路径可以在没有 key、没装 LLM SDK 的机器上运行。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import config


class ProviderNotConfigured(RuntimeError):
    """配置缺失或依赖未安装。消息里必须给出可执行的修复方法。"""


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_llm() -> Any:
    cfg = config.llm
    if not cfg.api_key:
        raise ProviderNotConfigured(
            "未配置 LLM_API_KEY，无法调用大模型。\n"
            "检索/建库不受影响；只有生成答案和 LLM 分块需要它。\n"
            "修复：在 .env 里填 LLM_API_KEY=sk-... 后重试。"
        )
    if not cfg.base_url:
        raise ProviderNotConfigured(
            f"无法从模型名 {cfg.model!r} 推断服务地址。\n"
            "修复：在 .env 里显式设置 LLM_BASE_URL（OpenAI 兼容的 /v1 地址）。"
        )

    try:
        from llama_index.llms.openai_like import OpenAILike
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ProviderNotConfigured(
            "缺少依赖 llama-index-llms-openai-like，无法创建 LLM 客户端。\n"
            "修复：pip install llama-index-llms-openai-like"
        ) from exc

    # 统一走 OpenAI 兼容协议：DeepSeek / 千问 / OpenAI / 智谱 / 本地 vLLM 都能接
    return OpenAILike(
        model=cfg.model,
        api_base=cfg.base_url,
        api_key=cfg.api_key,
        is_chat_model=True,
        is_function_calling_model=False,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        timeout=60.0,
        max_retries=2,
    )


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def _probe_dim(model: Any, cfg: config.EmbedConfig) -> None:
    """用一次极短推理确认输出维度与 EMBED_DIM 一致。

    维度不一致是"换 embedding 模型"最容易踩的坑：Milvus 插入/检索会报
    dimension mismatch，但报错信息很难定位到配置。
    """
    probe = model.get_text_embedding("dimension probe")
    actual = len(probe)
    if actual != cfg.dim:
        raise ProviderNotConfigured(
            f"embedding 维度不一致：{cfg.model} 实际输出 {actual} 维，"
            f"但 EMBED_DIM={cfg.dim}。\n"
            "修复：把 .env 里的 EMBED_DIM 改成实际维度，并重建索引"
            "（不同模型的向量不可混用）。"
        )


@lru_cache(maxsize=1)
def get_embed_model() -> Any:
    cfg = config.embedding

    if cfg.is_local:
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise ProviderNotConfigured(
                "缺少依赖 llama-index-embeddings-huggingface，无法加载本地模型。\n"
                "修复：pip install llama-index-embeddings-huggingface sentence-transformers"
            ) from exc

        kwargs: dict[str, Any] = {
            "model_name": cfg.model,
            "embed_batch_size": cfg.batch_size,
            # 显式指定缓存目录，避开 platformdirs 默认的 %LOCALAPPDATA%\llama_index
            "cache_folder": str(config.llama_index_cache_dir),
        }
        if cfg.max_length:
            kwargs["max_length"] = cfg.max_length
        model = HuggingFaceEmbedding(**kwargs)
        _probe_dim(model, cfg)
        return model

    # ---- API embedding（OpenAI 兼容协议）----
    if not cfg.provider:
        raise ProviderNotConfigured(
            f"无法判断 {cfg.model!r} 是本地模型还是 API 模型。\n"
            "修复：用 EMBED_LOCAL=true/false 明确指定。"
        )
    if not cfg.api_key:
        raise ProviderNotConfigured(
            f"使用 API embedding（{cfg.model}）需要密钥。\n"
            "修复：在 .env 里填 EMBED_API_KEY（或与 LLM 共用的 LLM_API_KEY）。"
        )
    if not cfg.base_url:
        raise ProviderNotConfigured(
            f"无法从 embedding 模型名 {cfg.model!r} 推断服务地址。\n"
            "修复：在 .env 里设置 EMBED_BASE_URL。"
        )

    try:
        from llama_index.embeddings.openai import OpenAIEmbedding
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ProviderNotConfigured(
            "缺少依赖 llama-index-embeddings-openai，无法使用 API embedding。\n"
            "修复：pip install llama-index-embeddings-openai"
        ) from exc

    model = OpenAIEmbedding(
        model=cfg.model,
        api_key=cfg.api_key,
        api_base=cfg.base_url,
        embed_batch_size=cfg.batch_size,
        timeout=60.0,
        max_retries=2,
    )
    _probe_dim(model, cfg)
    return model


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def reset_providers() -> None:
    """清空缓存。测试或热切换配置后使用。"""
    get_llm.cache_clear()
    get_embed_model.cache_clear()


def is_llm_ready() -> bool:
    """不创建客户端，只判断配置是否齐全（给 UI/CLI 做能力探测用）。"""
    return bool(config.llm.api_key and config.llm.base_url)


def is_embed_ready() -> bool:
    cfg = config.embedding
    if cfg.is_local:
        return True
    return bool(cfg.api_key and cfg.base_url)

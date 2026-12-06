# -*- coding: utf-8 -*-
"""全局配置：所有可变项集中在这里，业务代码不再直接读环境变量。

设计原则
--------
1. **只解析、不连接**：这里只把 `.env` 解析成结构化配置，不创建任何客户端、
   不加载模型、不校验 key。缺 key 或缺模型留给真正用到它的那一层去报错，
   这样"只跑检索/建库"可以在完全没有 LLM 配置的环境里运行。
2. **换厂商只改两行**：`LLM_MODEL` + `LLM_API_KEY`。base_url 按模型名前缀
   自动推断，只有接私有网关/小众厂商时才需要手填 `LLM_BASE_URL`。
3. **向后兼容**：`dashscope_api_key` / `model_path` 两个旧名字保留为别名，
   现有代码（util.py / milvus.py / semanticChunk.py 等）一行都不用改。

环境变量一览（带默认值的都可以不写）
------------------------------------
LLM_MODEL          qwen-turbo        模型名，决定 provider 与 base_url
LLM_API_KEY        -                 没有时回退读 DASHSCOPE_API_KEY
LLM_BASE_URL       -                 显式覆盖，优先级最高
LLM_TEMPERATURE    0.1               事实型 RAG 建议 0~0.2
LLM_MAX_TOKENS     1024
EMBED_MODEL        <项目>/models/bge-m3
EMBED_DIM          1024              换模型时必须同步改，并重建索引
EMBED_BATCH_SIZE   32
EMBED_MAX_LENGTH   -                 本地模型截断长度；不填则用库默认
EMBED_LOCAL        -                 true/false 强制指定本地 or API
EMBED_API_KEY      -                 API embedding 专用密钥，默认复用 LLM_API_KEY
EMBED_BASE_URL     -                 API embedding 端点，默认按模型名推断
MEDICAL_ALL_DATA_PATH / MEDICAL_DATA_PATH  医疗数据目录（可选覆盖）
RAG_CACHE_DIR      -                 缓存根目录，默认 <项目>/.cache
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
base_path = Path(__file__).parent
document_path = base_path / "文档"
structure_path = document_path / "结构分块"

# 必须在构建配置之前加载，否则读到的是空值
load_dotenv(base_path / ".env")

DEFAULT_LOCAL_EMBED_PATH = str(base_path / "models" / "bge-m3")

# ---------------------------------------------------------------------------
# provider 预设：新增厂商只需要在这里加一行
# ---------------------------------------------------------------------------
LLM_BASE_URLS: dict[str, str] = {
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "moonshot": "https://api.moonshot.cn/v1",
}

# 顺序有影响：先匹配到的赢。前缀统一小写。
LLM_PREFIXES: dict[str, tuple[str, ...]] = {
    "qwen": ("qwen",),
    "deepseek": ("deepseek",),
    "zhipu": ("glm-",),
    "moonshot": ("moonshot-", "kimi-"),
    "openai": ("gpt-", "chatgpt", "o1", "o3", "o4"),
}

# API embedding 的维度提示；本地模型不走这张表
EMBED_PRESETS: dict[str, dict[str, object]] = {
    "text-embedding-3-small": {"provider": "openai", "dim": 1536},
    "text-embedding-3-large": {"provider": "openai", "dim": 3072},
    "text-embedding-v3": {"provider": "qwen", "dim": 1024},
    "text-embedding-v4": {"provider": "qwen", "dim": 1024},
    "bge-m3": {"provider": "qwen", "dim": 1024},  # 裸名字视为百炼 API
}


# ---------------------------------------------------------------------------
# 环境变量读取
# ---------------------------------------------------------------------------
def _env(name: str, default: str = "") -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw or default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f".env 中 {name} 必须是数字，当前值：{raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f".env 中 {name} 必须是整数，当前值：{raw!r}") from exc


def _env_opt_int(name: str) -> int | None:
    raw = _env(name)
    if not raw:
        return None
    return _env_int(name, 0)


# ---------------------------------------------------------------------------
# 缓存目录
# ---------------------------------------------------------------------------
# llama-index / transformers / torch 默认往用户目录写缓存，在受限环境
# （沙箱、受控文件夹访问）下会 PermissionError。统一收到项目内，
# 可用 RAG_CACHE_DIR 覆盖。
cache_root = Path(_env("RAG_CACHE_DIR") or (base_path / ".cache")).expanduser()
llama_index_cache_dir = cache_root / "llama_index"

# setdefault：用户显式设置的环境变量优先
os.environ.setdefault("LLAMA_INDEX_CACHE_DIR", str(llama_index_cache_dir))
os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_root / "sentence_transformers"))


# ---------------------------------------------------------------------------
# 配置结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMConfig:
    model: str
    api_key: str
    provider: str
    base_url: str
    temperature: float
    max_tokens: int

    def describe(self) -> str:
        """给人看的摘要，**永远不包含 key**。"""
        base = self.base_url or "<未设置 base_url，需填 LLM_BASE_URL>"
        return f"{self.provider}/{self.model} @ {base} (t={self.temperature})"


@dataclass(frozen=True)
class EmbedConfig:
    model: str
    dim: int
    is_local: bool
    batch_size: int
    max_length: int | None
    provider: str = ""
    api_key: str = ""
    base_url: str = ""

    def describe(self) -> str:
        kind = "local" if self.is_local else f"api/{self.provider or 'unknown'}"
        extra = f", max_length={self.max_length}" if self.max_length else ""
        return f"{kind}:{self.model} (dim={self.dim}, batch={self.batch_size}{extra})"


# ---------------------------------------------------------------------------
# 推断逻辑
# ---------------------------------------------------------------------------
def infer_llm_provider(model: str) -> str:
    """按模型名前缀猜厂商；猜不到就归为 OpenAI 兼容协议。"""
    name = (model or "").strip().lower()
    for provider, prefixes in LLM_PREFIXES.items():
        if any(name.startswith(prefix) for prefix in prefixes):
            return provider
    return "openai_compatible"


def infer_embed_provider(model: str) -> str:
    preset = EMBED_PRESETS.get((model or "").strip().lower())
    return str(preset["provider"]) if preset else ""


def embed_dim_hint(model: str) -> int:
    preset = EMBED_PRESETS.get((model or "").strip().lower())
    return int(preset["dim"]) if preset else 1024


def looks_like_local_path(model: str) -> bool:
    """本地路径判定：盘符、绝对路径、已存在目录、HuggingFace org/model 形式。"""
    if re.match(r"^[A-Za-z]:[\\/]", model):
        return True
    if model.startswith(("/", "./", "../", "~")):
        return True
    if Path(model).expanduser().exists():
        return True
    if "/" in model and not model.lower().startswith(("text-embedding", "embedding-")):
        return True
    return False


def _infer_embed_is_local(model: str) -> bool:
    # 显式开关优先，用于消解歧义（例如裸名字 bge-m3 既是 HF 名也是百炼 API 名）
    flag = _env("EMBED_LOCAL").strip().lower()
    if flag in {"1", "true", "yes", "local"}:
        return True
    if flag in {"0", "false", "no", "api"}:
        return False
    return looks_like_local_path(model)


def _build_llm_config() -> LLMConfig:
    model = _env("LLM_MODEL", "qwen-turbo")
    provider = infer_llm_provider(model)
    base_url = _env("LLM_BASE_URL") or LLM_BASE_URLS.get(provider, "")
    api_key = _env("LLM_API_KEY") or _env("DASHSCOPE_API_KEY")
    return LLMConfig(
        model=model,
        api_key=api_key,
        provider=provider,
        base_url=base_url.rstrip("/"),
        temperature=_env_float("LLM_TEMPERATURE", 0.1),
        max_tokens=_env_int("LLM_MAX_TOKENS", 1024),
    )


def _build_embed_config() -> EmbedConfig:
    model = _env("EMBED_MODEL", DEFAULT_LOCAL_EMBED_PATH)
    is_local = _infer_embed_is_local(model)
    provider = "" if is_local else infer_embed_provider(model)
    api_key = "" if is_local else (
        _env("EMBED_API_KEY") or _env("LLM_API_KEY") or _env("DASHSCOPE_API_KEY")
    )
    base_url = "" if is_local else (
        _env("EMBED_BASE_URL") or LLM_BASE_URLS.get(provider, "")
    )
    return EmbedConfig(
        model=model,
        dim=_env_int("EMBED_DIM", embed_dim_hint(model) if not is_local else 1024),
        is_local=is_local,
        batch_size=_env_int("EMBED_BATCH_SIZE", 32),
        max_length=_env_opt_int("EMBED_MAX_LENGTH"),
        provider=provider,
        api_key=api_key,
        base_url=base_url.rstrip("/") if base_url else "",
    )


# ---------------------------------------------------------------------------
# 单例
# ---------------------------------------------------------------------------
llm = _build_llm_config()
embedding = _build_embed_config()

# 兼容别名：第二阶段（providers.py）落地后可以删除
dashscope_api_key = llm.api_key
model_path = embedding.model

# 数据目录：默认保持原来的硬编码，允许用环境变量覆盖
medical_all_data_path = _env("MEDICAL_ALL_DATA_PATH", str(base_path / "medical_data" / "full"))
medical_data_path = _env("MEDICAL_DATA_PATH", str(base_path / "medical_data" / "less"))


def describe() -> str:
    """打印当前生效配置（不含密钥），排查环境问题时用。"""
    return f"LLM   : {llm.describe()}\nEMBED : {embedding.describe()}"


if __name__ == "__main__":
    print(describe())

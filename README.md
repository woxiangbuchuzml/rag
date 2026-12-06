# RAG 知识库问答

一个面向工程实践的 RAG 示例项目：**离线建库**（解析 → 清洗 → 分块 → 向量化 → Milvus）+
**在线检索增强生成**（召回 → 过滤 → 上下文压缩 → Prompt → LLM），并附带一套可复现的检索评测。

## 特性

- **6 种分块策略**：固定窗口、句子、递归、语义、LLM 分块、按文档结构分块
- **配置驱动、厂商无关**：本地 `bge-m3` 或 API embedding 自由切换；LLM 支持 DeepSeek / 通义千问 / OpenAI / 智谱 / 月之暗面 / 本地 vLLM，换厂商只改 `.env` 两行
- **懒加载**：不调用大模型时（建库、检索、评测）不需要任何 API Key，也不加载 LLM SDK
- **检索评测**：`recall@k` / `MRR` / 空上下文率 / 无答案误召回率 / p50-p95 延迟 / 逐题明细
- **完整应用**：FastAPI 后端 + Vue3 前端的医疗问答示例

## 技术栈

| 环节 | 选型 |
|---|---|
| 解析 / 分块 / LLM 封装 | llama-index |
| Embedding | BAAI/bge-m3（本地，1024 维）或 OpenAI 兼容 API |
| 向量库 | Milvus Lite（单文件 / 目录，零运维） |
| 生成 | 任意 OpenAI 兼容模型（默认 qwen-turbo） |
| 服务 | FastAPI + uvicorn |
| 前端 | Vue3 + Vite |

## 快速开始

```powershell
# 1. 虚拟环境
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip

# 2. 依赖（检索/建库不需要 LLM SDK）
.\.venv\Scripts\python.exe -m pip install python-dotenv llama-index-core `
  llama-index-readers-file llama-index-embeddings-huggingface `
  pymilvus milvus-lite torch transformers sentence-transformers `
  pandas python-pptx pypdf

# 3. 下载本地 embedding 模型（约 2.3GB，默认落到 .\models\bge-m3）
.\.venv\Scripts\python.exe .\download.py

# 4. 配置
copy .env.example .env
.\.venv\Scripts\python.exe .\config.py      # 打印当前生效配置，不含密钥

# 5. 检索评测（零 API 成本）
.\.venv\Scripts\python.exe eval\eval_retrieval.py --strategy structure --filter-mode ge --topk 5

# 6. 完整 RAG（需要 LLM Key）
.\.venv\Scripts\python.exe -m pip install llama-index-llms-openai-like
.\.venv\Scripts\python.exe ragLLMGeneration.py
```

> 演示脚本（`vectorSearch.py`、`ragLLMGeneration.py`）默认读取 `文档/结构分块/`，
> 需要你自己放一份 PDF 进去；检索评测读取的是 `文档/`，开箱可用。

## 目录结构

```
config.py              统一配置（环境变量 → 结构化配置）
providers.py           LLM / Embedding 懒加载工厂（厂商无关）
util.py                解析、清洗、LLM 调用封装
dataClean.py           文本清洗
dataParse.py           目录批量解析
*Chunk.py              6 种分块策略
milvus.py              Milvus Lite 封装（embedding 懒加载代理）
ragPromptEnhancer.py   检索、过滤、上下文压缩、Prompt 模板
ragLLMGeneration.py    命令行版完整 RAG
vectorSearch.py        建库 + 检索演示
similarity.py          两段文本相似度
download.py            模型下载（含多级可写目录回退）
eval/                  检索评测（数据集 + 脚本 + 结果）
medical/               医疗问答应用（FastAPI + Vue3）
文档/                  示例语料
```

## 评测结果

语料 `文档/`，结构分块，30 个 chunk，20 题（15 可答 / 5 不可答），top_k=5：

| 配置 | R@1 | R@3 | R@5 | MRR | 空上下文率 | 无答案误召回 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| 相似度过滤 `>= 0.5` | 0.60 | 0.67 | 0.73 | 0.639 | 0.20 | 0.20 | 293ms | 494ms |
| 距离过滤 `<= 0.5`（旧逻辑） | 0.60 | 0.67 | 0.73 | 0.639 | 0.27 | 0.80 | 251ms | 343ms |

> 召回指标在过滤前计算，所以两种过滤模式的排序指标相同；差异体现在"哪些片段能进 prompt"。
> 语料较小且含重复文档，绝对值仅在同一语料内可比。

主要结论：

- 旧逻辑把相似度当距离用，导致 80% 的不可答题仍能拿到弱相关片段；
- 修正方向后误召回降到 20%，但仍有 20% 的可答题检索为空——可答/不可答的 top1 分数分布重叠（0.473–0.493 vs 0.535），单靠阈值无法兼顾；
- 未召回的 4 题全部是实体/列表类（数据源数量、分块大小、向量库名称、重排策略），是 dense 检索的典型弱项，适合用 BM25 混合检索补齐。

## 配置

所有可变项集中在 `.env`（参考 `.env.example`）：

```ini
# 换厂商只改这两行，base_url 按模型名前缀自动推断
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-...

# 本地 embedding（也可以用 API embedding）
EMBED_MODEL=models/bge-m3
EMBED_DIM=1024
```

改 embedding 模型时必须同步改 `EMBED_DIM` 并重建索引，代码里做了维度校验，不一致会直接报错。

## 已知限制

- 语料规模小，评测指标只适合做策略对比，不代表线上效果；
- 尚未实现重排、混合检索、增量更新与引用溯源；
- 结构分块会丢失部分原始元数据（文件路径/页码），不利于溯源；
- 检索延迟主要花在 CPU 上的 query embedding，与向量库无关。

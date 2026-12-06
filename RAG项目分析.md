# RAG 项目分析：ragbasic

项目共约 2200 行 Python，另有一个 Vue 前端，分两层：

- **根目录**：RAG 全流程的教学拆解。从解析、清洗、6 种分块、向量化入库、检索，到提示词增强和 LLM 生成，每一步一个文件。
- **`medical/`**：把上面的链路落成"医疗问答"应用，后端 FastAPI，前端 Vue3。

## 一、完整数据流链路

### 1. 离线索引链路（建库）

```mermaid
flowchart LR
    A[文档目录<br/>txt/pdf/pptx/csv] --> B[util.parse_all_formats<br/>SimpleDirectoryReader]
    B --> C[dataClean<br/>数据清洗]
    C --> D[分块<br/>6 种策略选 1]
    D --> E[bge-m3 向量化<br/>1024 维]
    E --> F[(Milvus Lite<br/>id / vector / text)]
```

清洗步骤依次为：去隐形字符 → NFKC 全角转半角 → 统一换行 → PPT 噪声清理 → 去 Markdown 标记 → 压缩空行。

### 2. 在线问答链路（`ragLLMGeneration.py`）

```mermaid
flowchart LR
    Q[用户问题] --> S[search_by_text<br/>问题向量化 + top_k=5]
    S --> F[filter_chunks<br/>阈值 0.5 / 长度≥10]
    F --> C[compress_context<br/>去重 + 截断 500 字]
    C --> P[build_prompt<br/>PROMPT_TEMPLATE]
    P --> L[qwen-turbo<br/>流式生成]
    L --> O[回答 / 文档中不存在]
```

### 3. 医疗问答应用链路（`medical/`）

```mermaid
flowchart TB
    V[Vue App.vue] -->|api.js fetch POST| API[FastAPI api.py :8080]
    API -->|/api/rebuild-index| R[index_medical_to_milvus]
    API -->|/api/ask| Ask[query_medical]
    R --> R1[读 CSV 多编码兜底] --> R2[仅 question 批量向量化 batch=32] --> R3[清空旧数据] --> R4[分批入库 200/批]
    Ask --> A1[检索 top5 → sources<br/>score=1-distance] --> A2[ragPromptEnhancer.get_prompt] --> A3[LLM 生成] --> A4[返回 answer + sources]
```

`threading.Lock` 保护 Milvus 的检索和重建，避免并发冲突。

## 二、模块拆分与文件

| 模块 | 文件 | 功能 |
|---|---|---|
| 配置 | `config.py`、`.env` | 路径常量（模型、文档、医疗数据目录）；dotenv 读取 `DASHSCOPE_API_KEY` |
| 模型准备 | `download.py` | modelscope 下载 `BAAI/bge-m3` |
| 数据加载 | `dataParse.py`、`util.parse_all_formats` | SimpleDirectoryReader 批量解析多格式文档，预览前 200 字 |
| 数据清洗 | `dataClean.py` | 控制字符/零宽字符、NFKC、换行统一、PPT 标记清理、Markdown 标记剔除、空行压缩 |
| 分块-固定 | `fixedSizeChunk.py` | 滑动窗口，500 字、重叠 50 |
| 分块-句子 | `sentenceChunk.py` | 按句末标点正则切句，N 句合并一块 |
| 分块-语义 | `semanticChunk.py` | `SemanticSplitterNodeParser`，相邻句向量相似度断点（98 分位） |
| 分块-递归 | `recursiveChunk.py` | `TokenTextSplitter` + 多级分隔符（段落→换行→句号→分号→逗号→空格） |
| 分块-LLM | `llmChunk.py` | 让 Qwen 按主题分块，`===CHUNK===` 作分隔符再解析 |
| 分块-结构 | `structureChunk.py` | PPT 按 text_sections；PDF 按页和编号/项目符号；CSV 每行一块并带表头；txt 整体保留 |
| 相似度 | `similarity.py` | 两段文本向量相似度（余弦/点积/欧氏） |
| 向量库 | `milvus.py` | 封装 MilvusClient：建/切/列库、建/删 collection、插入、按 id 查询、`search_by_text`；全局 `embed_model` |
| 检索 Demo | `vectorSearch.py` | 句子分块 → 入库 → 命令行循环检索 |
| 提示词增强 | `ragPromptEnhancer.py` | 检索、阈值过滤、上下文去重截断、提示词模板（RAG 核心） |
| LLM 封装 | `util.py` | qwen-turbo 客户端；`complete` / `stream_complete` / `chat` / `stream_chat` |
| 端到端 | `ragLLMGeneration.py` | 串起所有步骤的命令行问答 |
| 后端 API | `medical/backend/api.py` | FastAPI 路由、CORS、参数校验、异常转 HTTP 错误 |
| 后端业务 | `medical/backend/main.py` | CSV 加载、批量向量化、重建索引、问答 |
| 数据抽样 | `medical/backend/csvLess.py` | 全量 CSV 抽样 0.1% 作精简数据集 |
| 前端 | `medical/frontend/src/{App.vue,api.js,main.js,style.css}` | 提问框、回答、检索片段（含 score）、重建索引按钮 |
| 评测 | `eval/eval_retrieval.py`、`eval_set.jsonl` | 离线检索评测：recall@k、MRR、空上下文率、相似度校准，不调 LLM |
| 资料 | `文档/`、`板书/` | 测试语料和课程板书 |

## 三、关键技术

| 类别 | 技术 |
|---|---|
| RAG 框架 | LlamaIndex（SimpleDirectoryReader、Document、SemanticSplitterNodeParser、TokenTextSplitter、DashScope） |
| 嵌入模型 | BAAI/bge-m3（1024 维，本地 HuggingFace，批量嵌入） |
| 向量库 | Milvus Lite（pymilvus MilvusClient，本地 .db，load/release collection） |
| LLM | 阿里通义千问 qwen-turbo（DashScope），支持流式 |
| 分块策略 | 定长重叠、句子、语义断点、递归分隔符、LLM、文档结构 |
| 提示词工程 | 角色/任务/上下文/要求模板，"只基于文档回答"约束，阈值过滤 + 上下文压缩 |
| 后端 | FastAPI、Pydantic、Uvicorn、CORS、线程锁、pandas（多编码兜底） |
| 前端 | Vue 3 `<script setup>`、Vite、fetch |
| 评测 | recall@k、MRR、子串匹配式 gold 标注 |

## 四、发现的问题

1. **过滤方向可能写反**：`filter_chunks` 保留 `distance <= 0.5`，但 Milvus 默认 COSINE 越大越相似。`eval_retrieval.py` 的 `--filter-mode le/ge` 正是用来验证这点。
2. **API Key 在 `.env` 中**，不要提交或分享。
3. **`main.py::_delete_all_entities` bug**：`[rows["id"] for row in rows]` 应为 `row["id"]`，仅兜底分支触发。
4. **`csvLess.py` 抽样 bug**：`<1` 时设为 1，随后被 `int(...)` 覆盖，小文件抽到 0 行。
5. **`query_medical` 检索两次**：一次用于展示 sources，一次在 `get_prompt` 中。
6. **医疗问答只向量化 question**，而 prompt 中的 text 是"问+答"，检索本质是"问题对问题"。
7. **其他小问题**：
   - `structureChunk._chunk_ppt_document` 分组逻辑无效。
   - `util.chat` 的消息顺序为 USER 在 SYSTEM 前。
   - `llmChunk` 未过滤空块。
   - `ragPromptEnhancer` 中的 `DB_NAME` 覆盖了从 `vectorSearch` 导入的同名变量。
8. **能力缺口**：没有 rerank、混合检索（BM25）、多轮记忆和 query 改写，属于基础版 RAG。

import threading
import time
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd

import config
import milvus
import ragPromptEnhancer
import util
from ragPromptEnhancer import DB_NAME, COLLECTION, DIMENSION

EMBED_BATCH_SIZE=32
INSERT_BATCH_SIZE=200
_db_lock = threading.Lock()

# 1. 数据的分块
def load_medical_qa(data_dir: str) -> List[Dict[str, str]]:
    # 1. 读取目录下面所有的csv文件，每行是一条回答
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv")) # 收集csv文件
    if not csv_files:
        raise FileNotFoundError(f"当前目录{data_dir} 里面没有csv文件")

    # 2. 存放解析后的问答列表
    qa_list: List[Dict[str, str]] = []
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]

    # 3. 循环处理csv文件
    for csv_file in csv_files:
        df = None
        for enc in encodings:
            try:
                df = pd.read_csv(
                    csv_file,
                    header=None,
                    names=["question", "answer"],
                    encoding=enc,
                )
                break
            except UnicodeError:
                continue
        if df is None:  # 所有的编码格式去打开csv文件都是失败的
            df = pd.read_csv(csv_file, header=None, names=["question", "answer"])

        df = df.fillna("")
        for _, row in df.iterrows():
            question=str(row["question"]).strip()
            answer = str(row["answer"]).strip()
            if question:
                qa_list.append(
                    {
                        "question":question,
                        "answer":answer,
                    }
                )

    if not qa_list:
        raise ValueError(f"目录 {data_dir} 中间没有有效的医疗问答数据")
    return qa_list

# 2.1 在进程内只创建一次milvus连接
def _ensure_milvus_connect() -> None:
    if milvus.get_client() is not None:
        return
    milvus.use_db(DB_NAME)

# 2.2 卸载collection的内存索引，还要保持milvus的连接不断开
def _release_collection_only() -> None:
    client = milvus.get_client()
    if client is None:
        return
    try:
        client.release_collection(collection_name=COLLECTION)
    except Exception:
        pass

# 2.3 删除collection中的全部数据，为重建索引提供空间
def _delete_all_entities() -> None:
    client = milvus.get_client()
    try:
        client.delete(collection_name=COLLECTION, filter="id>=0")
        return
    except Exception:
        pass
    # 一次性删除异常，可以考虑分批删除
    batch_size = 1000
    while True:
        rows = client.query(
            collection_name=COLLECTION,
            filter="id>=0",
            output_fields=["id"],
            limit=batch_size,
        )
        if not rows:
            break
        client.delete(collection_name=COLLECTION, ids=[rows["id"] for row in rows])
        if len(rows) < batch_size:
            break

# 2.4 连接milvus数据库，把collection加载到内容，供检索使用
def connect_db() -> None:
    _ensure_milvus_connect()
    client = milvus.get_client()
    if client.has_collection(COLLECTION):
        client.load_collection(collection_name=COLLECTION)


# 2. 创建向量数据库
def init_medical_db() -> None:
    # 1. 获取milvus的客户端
    _ensure_milvus_connect()
    client = milvus.get_client()
    # 2. 首次建库
    if not client.has_collection(COLLECTION):
        client.create_collection(collection_name=COLLECTION, dimension=DIMENSION)
        return
    # 3. 重建索引的时候，先把内存中的集合卸载
    _release_collection_only()
    # 4. 加载集合
    try:
        client.load_collection(collection_name=COLLECTION)
    except Exception:
        pass
    # 5. 清空旧的向量数据
    _delete_all_entities()
    _release_collection_only()

# 3. 数据向量化
def build_milvus_rows(
        qa_list: List[Dict[str, str]],
        embed_bath_size: int=EMBED_BATCH_SIZE,
) -> List[Dict[str, Any]]:
    # 1. 只转换question
    questions = [qa["question"] for qa in qa_list]
    # 2. 记录所有的向量数组
    vectors: List[List[float]] = []

    # 3. 按照批处理来向量化
    for start in range(0, len(questions), embed_bath_size):
        batch_texts = questions[start: start+embed_bath_size]
        batch_vectors = milvus.embed_model.get_text_embedding_batch(texts=batch_texts)
        vectors.extend(batch_vectors)
        # 看向量化的进度
        print(f"已经执行完向量化 {min(start + embed_bath_size, len(questions))} / {len(questions)}条")

    # 4. 处理向量化结果
    if len(vectors) != len(qa_list):
        raise ValueError(
            f"向量数 {len(vectors)} 与问答数 {len(qa_list)} 数目不一致"
        )

    # 5. 构建待插入的数据
    rows: List[Dict[str, Any]] = []
    for i , (qa, vector) in enumerate(zip(qa_list, vectors), start=1):
        text = f"问：{qa["question"]}\n答：{qa["answer"]}"
        rows.append(
            {
                "id":i,
                "vector":vector,
                "text": text,
                "question":qa["question"],
                "answer":qa["answer"],
            }
        )
    print(f"构造待插入数据 {len(rows)}条")
    return rows

# 4. 向量化的数据插入向量数据库
def insert_data(
        rows: List[Dict[str, Any]],
        batch_size: int = INSERT_BATCH_SIZE,
) -> int:
    total = len(rows)
    inserted = 0

    for batch_idx, start in enumerate(range(0, total, batch_size)) :
        batch = rows[start: start + batch_size]
        milvus.insert(COLLECTION, batch)
        inserted += len(batch)
        print(f"已经入库 {inserted}/{total} 条")
        if start + batch_size < total:
            time.sleep(0.5)

    print(f"已经完成入库：{inserted} 条， 向量维度 {DIMENSION}")
    return inserted

# 5. 数据检索
def search_medical(question: str, top_k: int = 5) -> List[dict]:
    # 1. 连接数据库
    connect_db()
    # 2. 查询操作
    results = milvus.search_by_text(
        collection_name=COLLECTION,
        text=question,
        limit=top_k,
        fields=["id", "text", "question", "answer"],
    )
    # 3. 结果返回
    return results[0] if results else []


# 6. 提示词增强
def get_prompt(
        question:str,
        top_k:int=5,
        max_distance:float=0.5,
        max_chars:int=500,
) -> str:
    connect_db()
    return ragPromptEnhancer.get_prompt(
        question=question,
        top_k=top_k,
        max_distance=max_distance,
        max_chars=max_chars
    )

# 7. LLM生成
def get_answer(
        prompt: str,
) -> str:
    answer = "".join(util.stream_complete(prompt))
    return answer

# 8. 提供可被api调用的方法 -> 重建索引
def index_medical_to_milvus() -> int:
    with _db_lock:
        _release_collection_only()
        init_medical_db()
        qa_list = load_medical_qa(config.medical_data_path)
        rows = build_milvus_rows(qa_list)
        return insert_data(rows)

# 9. 提供可被api调用的方法   -> 用户提问
def query_medical(question: str) -> dict:
    with _db_lock:
        hits = search_medical(question=question)
        rank = 0
        sources =[]
        for hit in hits:
            text = hit.get("entity").get("text")
            rank +=1
            entity = hit.get("entity")
            sources.append(
                {
                    "rank":rank,
                    "score": round(1.0 - hit.get("distance", 1.0), 4),
                    "text":text,
                    "metadata":{
                        "question": entity.get("question"),
                        "id": entity.get("id"),
                    }
                }
            )
        prompt = get_prompt(question)
        _release_collection_only()
    answer = get_answer(prompt)
    if answer == "文档中不存在。":
        return {"answer":answer, "sources":""}
    return {"answer":answer, "sources":sources}


if __name__ == "__main__":
    # results = search_medical(question="我有点头疼，请问该怎么办？")
    # for result in results:
    #     print(result)

    prompt = get_prompt(question="我有点头疼，请问该怎么办？")
    print(prompt)

    answer = get_answer(prompt=prompt)
    print("大模型返回结果：")
    print(answer)
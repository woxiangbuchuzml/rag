from pymilvus import MilvusClient
import config
import providers
from typing import List, Dict, Any, Optional

client : MilvusClient = None

# 1. 连接milvus
def connect(dbpath : str) -> MilvusClient:
    global client
    client = MilvusClient(str(dbpath))
    return client

# 2. 获取client
def get_client() -> MilvusClient:
    return client

# 3. 创建db
def create_db(dbname : str) -> MilvusClient:
    return connect(config.base_path / f"{dbname}.db")

# 4. 切换db  use db
def use_db(dbname : str) -> MilvusClient:
    return connect(config.base_path / f"{dbname}.db")

# 5. 列出所有的db
def list_dbs() -> List[str]:
    return [p.stem for p in config.base_path.glob("*.db")]

# 6. 创建collection
def create_collection(name: str, dimension: int) -> None:
    client = get_client()
    if client.has_collection(name):
        client.drop_collection(collection_name=name)
    client.create_collection(collection_name=name, dimension=dimension)

# 7. 删除collection
def drop_collection(name:str) -> None:
    get_client().drop_collection(collection_name=name)

# 8. 插入数据
def insert(collection_name : str, rows: List[Dict[str, Any]]) -> Dict:
    return get_client().insert(collection_name=collection_name, data=rows)

# 9. 查询数据
def get_by_ids(collection_name: str, ids: List[int], fields: Optional[List[str]] = None) -> List[Dict]:
    return get_client().get(collection_name=collection_name, ids=ids, output_fields=fields)

# 声明向量模型（懒加载：第一次访问 milvus.embed_model 时才真正加载）
# 用模块级 __getattr__ 保持 `milvus.embed_model` 这个旧写法完全不变，
# 但 import milvus 时不再加载 2GB 的模型。
def __getattr__(name: str):
    if name == "embed_model":
        return providers.get_embed_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# 10. 向量查询
def search_by_text(
        collection_name:str,
        limit: int=5,
        text: str="",
        fields: Optional[List[str]] = None,
) -> List[List[dict]]:
    # 注意：这里必须走 providers，不能写裸的 embed_model——
    # 模块级 __getattr__ 只对"外部属性访问"生效，函数内部的全局名查找不会触发它。
    vectors = [providers.get_embed_model().get_text_embedding(text)]
    return get_client().search(
        collection_name=collection_name,
        data=vectors,
        limit=limit,
        output_fields=fields,
    )


if __name__ == "__main__":
    use_db("bit")
    # create_collection("01", 1024)
    # embed_model = HuggingFaceEmbedding(model_name=config.model_path)
    # text = "你好，世界"
    # vec = embed_model.get_text_embedding(text)
    #
    # print(insert("01", [{"id": 1, "vector": vec, "text":text}]))
    # print(insert("01", [{"id": 2, "vector": vec, "text":text}]))
    # print(insert("01", [{"id": 3, "vector": vec, "text":text}]))
    # get_client().load_collection(collection_name="01")
    # print(get_by_ids(collection_name="01", ids=[1], fields=["id", "vector", "text"]))
    # datas = ["小明是一个大帅哥", "小明长得很好看", "今天中午吃点什么呢？", "我们正在学习RAG的课程"]
    # i=4
    # for data in datas:
    #     vector = embed_model.get_text_embedding(data)
    #     insert("01", [{"id":i, "vector": vector, "text": data}])
    #     i = i+1
    get_client().load_collection(collection_name="01")
    text = "有很多女孩喜欢小明"
    results = search_by_text("01", text=text, limit=2)
    print(results)
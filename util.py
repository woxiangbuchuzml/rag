# -*- coding: utf-8 -*-
"""数据解析 / 清洗 + LLM 调用封装。

LLM 客户端在这里改成**懒加载**：
`import util` 不再创建任何客户端、不再要求配置 key，
只有第一次 `complete/stream_complete/chat/stream_chat` 时才向 providers 取实例。

因此分块、建库、检索这些只依赖本地 embedding 的路径，
可以在完全没有大模型配置的机器上运行。
"""

from __future__ import annotations

from typing import Generator, List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.schema import Document

import providers


# 把目录下面所有的文件都解析出来
def parse_all_formats(input_dir):
    reader = SimpleDirectoryReader(
        input_dir=input_dir
    )
    return reader.load_data()


# 把目录下面所有的问文件清洗一下
def clean_all_formats(input_dir) -> List[Document]:
    import dataClean

    docs = parse_all_formats(input_dir)
    cleaned_docs = []

    for doc in docs:
        cleand_doc = dataClean.clean_doc(doc)
        cleaned_docs.append(cleand_doc)

    return cleaned_docs


# 获取 LLM 实例（懒加载，进程内只创建一次）
def get_llm():
    return providers.get_llm()


def create_qwen_turbo_llm(*args, **kwargs):
    """已废弃：仅为兼容旧调用保留。实际厂商由 config.llm 决定。"""
    return get_llm()


def _messages(user_prompt: str, sys_prompt: str | None = None) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    # system 必须排在前面：部分厂商（如 DeepSeek）对消息顺序有要求
    if sys_prompt:
        messages.append(ChatMessage(role=MessageRole.SYSTEM, content=sys_prompt))
    messages.append(ChatMessage(role=MessageRole.USER, content=user_prompt))
    return messages


# 单独对话
def complete(prompt: str) -> str:
    return get_llm().chat(_messages(prompt)).message.content


# 单独对话（流式返回）
def stream_complete(prompt: str) -> Generator[str, None, None]:
    for chunk in get_llm().stream_chat(_messages(prompt)):
        if chunk.delta:
            yield chunk.delta


# 多轮对话
def chat(user_prompt: str, sys_prompt: str) -> str:
    return get_llm().chat(_messages(user_prompt, sys_prompt)).message.content


# 多轮对话（流式）
def stream_chat(user_prompt: str, sys_prompt: str) -> Generator[str, None, None]:
    for chunk in get_llm().stream_chat(_messages(user_prompt, sys_prompt)):
        if chunk.delta:
            yield chunk.delta


if __name__ == "__main__":
    for text in stream_chat("介绍一下什么是RAG，包括它的起源、发展和现状", "限制在300字以内"):
        print(text, end="", flush=True)
    print()

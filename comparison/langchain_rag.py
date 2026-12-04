"""LangChain 版 RAG，与 src/rag.py 手写版逐步对照。

安装依赖（仅在想实际运行时需要）：
    pip install langchain langchain-openai langchain-community faiss-cpu

这个文件不改动主项目：核心代码仍然零依赖，这里只做学习对照。
运行前设置环境变量 OPENAI_API_KEY，或按 LangChain 规范配置。
"""

import os

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def build_and_ask(data_dir, question, api_base=None, model="gpt-4o-mini"):
    # ① 文档加载：手写版 loaders.py 支持 md/txt，这里一行搞定
    loader = DirectoryLoader(data_dir, glob="**/*.md", loader_cls=TextLoader)
    docs = loader.load()

    # ② 文档切分：手写版 chunking.py 自己控制 chunk_size / overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", " "],
    )
    chunks = splitter.split_documents(docs)

    # ③ Embedding + ④ 向量库：手写版 embeddings.py + vectorstore.py 两个模块
    #    这里一行完成编码、建库、存储
    embeddings = OpenAIEmbeddings(
        base_url=api_base,
        model="text-embedding-3-small",
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # ⑤ 检索：手写版 store.search(query_vector, top_k)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ⑥ 拼 Prompt + ⑦ 生成：手写版 llm.generate() 里手动 f-string 拼接
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是知识库问答助手。只根据提供的资料回答；资料中没有就说不知道。\n\n资料：{context}"),
        ("human", "{question}"),
    ])
    llm = ChatOpenAI(base_url=api_base, model=model, temperature=0)
    output_parser = StrOutputParser()

    # LCEL 管道：把 检索 → 拼 prompt → 生成 → 解析输出 串成一条链
    def format_docs(docs):
        return "\n\n".join(d["page_content"] for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | output_parser
    )

    return chain.invoke(question), len(chunks)


if __name__ == "__main__":
    answer, n = build_and_ask(
        data_dir="../data/raw",
        question="RAG 是什么？",
        api_base=os.getenv("API_BASE"),
        model=os.getenv("MODEL", "gpt-4o-mini"),
    )
    print(f"切分出 {n} 个 chunk")
    print("回答：", answer)

from agent.rag.milvus_client import MilvusHandler
from loguru import logger
from agent.rag.spliter import MarkdownSplitter
from agent.rag.rag_config import COLLECTION_NAME, CHUNK_SIZE, OVERLAP


def save_data(content: str, file_name: str, collection_name: str = COLLECTION_NAME, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = OVERLAP):
    milvus_client = MilvusHandler(collection_name)
    milvus_client.drop_collection() # 防止有东西，冲突
    milvus_client.create_collection()

    splitter = MarkdownSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_markdown(content)

    for chunk_id, chunk in enumerate(chunks):
        embedding_result = milvus_client.embedding(chunk)
        one_insert_data = [
            {
                "embedding": embedding_result["data"][0]["embedding"],
                'chunk_id': chunk_id,
                'text': chunk,
                'file_name': file_name
            }
        ]

        try:
            insert_response = milvus_client.insert_data(data=one_insert_data)
            logger.info(insert_response)
        except Exception as e:
            logger.info(f"insert error {e}")

    milvus_client.get_data_count()

if __name__ == "__main__":
    with open("test/拓维战略输入文档.md", "r") as f:
        content = f.read()
    file_name = "拓维战略输入文档.md"
    save_data(content, file_name)

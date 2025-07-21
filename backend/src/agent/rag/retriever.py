from agent.rag.milvus_client import MilvusHandler
import json
from loguru import logger
from typing import List, Dict
from agent.rag.rag_config import COLLECTION_NAME, THRESHOLD, TOPK, TOPN


class Retriever():
    def __init__(self, 
                 collection_name: str = COLLECTION_NAME,
                 threshold: float = THRESHOLD,
                 topK: int = TOPK,
                 topN: int = TOPN):
        self.milvus_client = MilvusHandler(collection_name)
        self.threshold = threshold
        self.topK = topK
        self.topN = topN

    def __call__(self, query: str):
        embedding_result = self._embedding(query) 
        rerank_result = self._rerank(query, embedding_result)
        
        return rerank_result
        
    def _embedding(self, query: str):
        # 检查必填参数
        required_params = {
            "query": query
        }
        for name, value in required_params.items():
            if value is None:
                raise ValueError(f"Parameter '{name}' cannot be None")

        embedding_result = self.milvus_client.embedding(query)
        search_vectors = [embedding_result["data"][0]["embedding"]]

        search_results = self.milvus_client.search_vectors(query_vectors=search_vectors, limit=self.topK)

        all_search_result = []
        for hits in search_results:
            for hit in hits:
                if hit.score < self.threshold:
                    continue
                all_search_result.append(
                    {
                        "file_name": hit.entity.get("file_name", ""),
                        "chunk_id": hit.entity.get("chunk_id", ""),
                        "text": hit.entity.get("text", ""),
                    }
                )
                
        return all_search_result
    
    def _rerank(self, query: str, embedding_result: List[Dict]):
        all_save_result = []

        if embedding_result == []:
            return all_save_result
        
        passages = [one_search_result["text"] for one_search_result in embedding_result]
        rerank_result = self.milvus_client.rerank(query, passages)


        rerank_scores = [result["relevance_score"] for result in sorted(
            rerank_result["results"], 
            key=lambda x: x["index"]
        )]

        all_search_result_ = []
        for rerank_score, one_search_result in zip(rerank_scores, embedding_result):
            one_search_result["score"] = rerank_score
            all_search_result_.append(one_search_result)
                
        sorted_result = sorted(all_search_result_, key=lambda x: x['score'], reverse=True)

        for one_save_result in sorted_result:
            if len(all_save_result) == self.topN:
                break
                
            all_save_result.append(one_save_result)
        
        return all_save_result

if __name__ == "__main__":
    retriever = Retriever()

    query = "epitaxy of Ge-Sb-Te phase-change memory alloys"

    # Test embedding
    print("Testing _embedding method...")
    embedding_result = retriever._embedding(query)
    print(f"Embedding results count: {len(embedding_result)}")
    print("First result:")
    print(json.dumps(embedding_result[0], indent=2))
    
    # Test reranking
    print("\nTesting _rerank method...")
    rerank_result = retriever._rerank(query, embedding_result)
    print(f"Reranked results count: {len(rerank_result)}")
    print("Top result after reranking:")
    print(json.dumps(rerank_result[0], indent=2))

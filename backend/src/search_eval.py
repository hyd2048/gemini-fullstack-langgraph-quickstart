import numpy as np
import json
import os
from dotenv import load_dotenv
import requests
from typing import List
from agent.chat.llm import ChatOpenAI
from eval.eval_prompt import relevance_prompt


class EmbeddingClient:
    def __init__(self, base_url: str, api_key: str, embdding_model: str):
        self.base_url = base_url
        self.api_key = api_key
        self.embdding_model = embdding_model

    def embedding(self, query: str):
        if not isinstance(query, str):
            return {"code": 500, "message": "query类型不是字符串", "result": None}
        
        url = f"{self.base_url}/embeddings"
        payload = {
            "model": self.embdding_model,
            "input": query
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        response = requests.post(url, json=payload, headers=headers).json()
        return response

    def batch_embedding(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for t in texts:
            res = self.embedding(t)
            vec = res.get("data", [{}])[0].get("embedding", None)
            if vec:
                vectors.append(vec)
            else:
                print("Embedding failed for:", t)
                vectors.append([0]*1024)
        return np.array(vectors)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.dot(a_norm, b_norm.T)

    
def llm_relevance_score(llm, model_search_result: str, human_search_result: str) -> int:
    prompt = relevance_prompt.format(model_search_result=model_search_result, 
                                     human_search_result=human_search_result)
    score_str = llm(prompt).split("</think>")[1].strip()

    try:
        return int(score_str)
    except:
        return 0


def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data


if __name__ == "__main__":
    # ===== 1. 初始化API客户端 =====
    load_dotenv()

    # OpenAI API 配置
    OPENAI_API_BASE = os.getenv("OPENAI_BASE_URL")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    llm = ChatOpenAI(
        model_name="tw/npu/DeepSeek-R1",
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY
    )

    embedding = EmbeddingClient(
        embdding_model="tw/gpu/bge-m3",
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY
    )

    # ====== 2. 数据准备 ======
    search_result = read_json("eval/eval_dataset.json").get("search_result")
    model_search_result = read_json("eval/model_result.json").get("model_search_result")

    # 把 key 和内容合并，形成用于语义匹配的文本
    H = [f"{k} {v}" for k, v in search_result.items()]
    M = [f"{k} {v}" for k, v in model_search_result.items()]

    # ===== 3. 向量化 =====
    emb_H = embedding.batch_embedding(H)
    emb_M = embedding.batch_embedding(M)

    # ===== 4. 相似度矩阵 =====
    sim_matrix = cosine_similarity(emb_M, emb_H)

    # ===== 5. 匹配规则 =====
    threshold = 0.7
    matches = sim_matrix >= threshold

    # Precision / Recall / F1
    hit_count = np.sum(np.any(matches, axis=1))
    precision = hit_count / len(M)
    recall = np.sum(np.any(matches, axis=0)) / len(H)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    # Jaccard
    intersection = hit_count
    union = len(M) + len(H) - intersection
    jaccard = intersection / union

    # LLM 相关性评分
    llm_scores = []
    for i in range(len(M)):
        best_match_idx = np.argmax(sim_matrix[i])
        score = llm_relevance_score(llm, M[i], H[best_match_idx])
        llm_scores.append(score)
    avg_relevance = np.mean(llm_scores)

    # ===== 6. 输出结果 =====
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1: {f1:.2f}")
    print(f"Jaccard: {jaccard:.2f}") 
    print(f"相关性均分: {avg_relevance:.2f}")
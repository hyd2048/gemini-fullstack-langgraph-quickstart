from loguru import logger
from pymilvus import MilvusClient, DataType
from pymilvus.exceptions import MilvusException
from src.agent.rag.milvus_config import custom_schema_template,  custom_index_template
import requests
from typing import List, Dict
from dotenv import load_dotenv
import os

load_dotenv()


class MilvusHandler:
    def __init__(self, collection_name: str = None, 
                 schema_template: list[dict] = custom_schema_template, 
                 index_template: list[dict] = custom_index_template,
                 dimension : int = 1024):
        
        self.collection_name = collection_name
        self.dimension = dimension
        self.schema_template = schema_template
        self.index_template= index_template

        self.base_url = os.getenv("OPENAI_BASE_URL")
        self.api_key = os.getenv("OPENAI_API_KEY")

        # self.embdding_model = "BAAI/bge-m3"
        # self.rerank_model = "BAAI/bge-reranker-v2-m3"
        
        self.embdding_model = "tw/gpu/bge-m3"
        self.rerank_model = "tw/gpu/bge-reranker-v2-m3"
        
        self.client = MilvusClient("./src/agent/rag/DeepResearch.db")
        
    def create_collection(self, ) -> None:
        if self.collection_name in self.client.list_collections():
            print(f"Collection '{self.collection_name}' already exists. Skipping creation.")
            return

        self.schema = self.client.create_schema(auto_id=True, enable_dynamic_field=True)
        for schema_ in self.schema_template:
            self.schema.add_field(**schema_)
            
        self.index_params = self.client.prepare_index_params()
        for index_ in self.index_template:
            self.index_params.add_index(**index_)
        
        self.client.create_collection(collection_name=self.collection_name, schema=self.schema, index_params=self.index_params)

    def drop_collection(self, collection_name=None):
        if collection_name == None:
            collection_name = self.collection_name
        self.client.drop_collection(collection_name=collection_name)
    
    def insert_data(self, data):
        return self.client.insert(collection_name=self.collection_name, data=data)
    
    def search_vectors(self, query_vectors: list[list[float]], filter=None, limit=5):
        return self.client.search(collection_name=self.collection_name, data=query_vectors, limit=limit, filter=filter, output_fields=["*"])
   
    def search_by_id(self, entity_ids):
        return self.client.get(collection_name=self.collection_name, ids=entity_ids, output_fields=["*"])
    
    def list_collections(self):
        return self.client.list_collections()
    
    def query_collection(self, limit=10):
        res = self.client.query(collection_name=self.collection_name, limit=limit, filter="", output_fields=["*"])
        return res
      
    def embedding(self, query: str = None):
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

        response = requests.request("POST", url, json=payload, headers=headers).json()
        
        return response
    
    def rerank(self, query: str = None, passages: List[str] = None):
        
        url = f"{self.base_url}/rerank"

        payload = {
            "model": self.rerank_model,
            "query": query,
            "documents": passages
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = requests.request("POST", url, json=payload, headers=headers).json()
        
        return response

    def get_data_count(self) -> int:
        """
        获取指定集合中的数据量（向量的数量）。
        
        :return: 返回集合中的数据量。
        """
        try:
            # 获取集合的统计信息
            response = self.client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["count(*)"]
            )
            print(f"Collection '{self.collection_name}' contains {response[0]['count(*)']} data entries.")
            return response[0]['count(*)']
        except MilvusException as e:
            logger.error(f"Error getting data count for collection '{self.collection_name}': {e}")
            raise

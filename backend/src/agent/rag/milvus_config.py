from pymilvus import DataType

# 存储字段
custom_schema_template = [
    {"field_name": "id", "datatype": DataType.INT64, "is_primary": True},
    {"field_name": "embedding", "datatype": DataType.FLOAT_VECTOR, "is_primary": False, "dim": 1024},
    {"field_name": "chunk_id", "datatype": DataType.INT64, "is_primary": False},
    {"field_name": "text", "datatype": DataType.VARCHAR, "is_primary": False, "max_length": 4096},
    {"field_name": "file_name", "datatype": DataType.VARCHAR, "is_primary": False, "max_length": 512},
]

# 索引定义
custom_index_template = [
    {"field_name": "embedding", "index_type": "IVF_FLAT", "params": {"nlist": 128}, "metric_type": "COSINE"}
    ]

import json
import os
from dotenv import load_dotenv
from src.agent.chat.llm import ChatOpenAI
from src.eval.eval_prompt import eval_prompt

load_dotenv()

# OpenAI API 配置
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 读取json
def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

llm = ChatOpenAI(
        model_name="tw/npu/DeepSeek-R1",
        base_url=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY
    )


human_report = read_json("src/eval/eval_dataset.json").get("human_report")
model_report = read_json("src/eval/model_result.json").get("model_report")

prompt = eval_prompt.format(human_report=human_report, model_report=model_report)
response = llm.stream_chat(prompt)
for res in response:
        print(res, end="")
# print(model_report)
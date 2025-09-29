import os
from src.agent.configuration import Configuration
from src.agent.prompts import summary_instructions
from src.agent.chat.llm import ChatOpenAI
from src.agent.utils.output_utils import repair_output
from dotenv import load_dotenv

load_dotenv()

def summarize_content(query: str, content: str):
    if not content.strip():
        return "无内容可供摘要。"
    config = Configuration()

    llm = ChatOpenAI(
        model_name=config.answer_model,  
        api_key=os.getenv("OpenRouter_API_KEY"),
        base_url=os.getenv("OpenRouter_BASE_URL")
    )

    try:
        response = repair_output(llm(summary_instructions.format(query=query, content=content)))
        return response
    
    except Exception as e:
        return f"[摘要失败] {str(e)}"
    





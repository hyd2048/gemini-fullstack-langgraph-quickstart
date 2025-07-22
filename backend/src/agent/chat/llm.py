import os
from openai import OpenAI
from typing import List, Dict, Optional, Union
from dotenv import load_dotenv

load_dotenv()

class ChatOpenAI:
    def __init__(
            self, 
            model_name: str, 
            api_key: str, 
            base_url: str, 
            temperature: float = 0.6,
            max_tokens: int = 8192,
            top_p: float = 0.95):
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

    def __call__(self, messages: Optional[Union[List[Dict], str]]):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        response = self.client.chat.completions.create(
            messages=messages,
            model=self.model_name,
            max_tokens=self.max_tokens,
            stream=False,
            temperature=self.temperature,
            top_p = self.top_p
            )

        return response.choices[0].message.content

    def stream_chat(self, messages: Optional[Union[List[Dict], str]]):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        completion = self.client.chat.completions.create(
            messages=messages,
            model=self.model_name,
            max_tokens=self.max_tokens,
            stream=True,
            temperature=self.temperature,
            top_p = self.top_p
            )

        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
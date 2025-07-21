

import os
from typing import Dict, List
from fastapi import HTTPException
import requests


def search_with_serpapi(query: str, api_key: str, engine: str):
    """
    Search with SerpAPI and return the contexts.
    """
    params = {
        "api_key": api_key,
        "q": query,
        "engine": engine,
        "num": os.getenv("REFERENCE_COUNT", "10"),
    }
    
    response = requests.get(
        "https://serpapi.com/search",
        params=params,
        timeout=int(os.getenv("DEFAULT_SEARCH_ENGINE_TIMEOUT", "30"))
    )
    
    if not response.ok:
        print(f"{response.status_code} {response.text}")
        raise HTTPException(response.status_code, "Search engine error.")
    
    json_content = response.json()
    
    try:
        contexts = json_content["organic_results"][:int(os.getenv("REFERENCE_COUNT", "10"))]
    except KeyError:
        print(f"Error encountered: {json_content}")
        return []
    
    return contexts

def search_with_tavily(query: str, api_key: str) -> List[Dict]:
    """
    Search with Tavily API and return the formatted results.
    """
    url = "https://api.tavily.com/search"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "query": query,
        "auto_parameters": False,
        "topic": "general",
        "search_depth": "basic",
        "chunks_per_source": 3,
        "max_results": int(os.getenv("REFERENCE_COUNT", "10")),
        "days": 7,
        "include_answer": True,
        "include_raw_content": True,
        "include_images": False,
        "include_image_descriptions": False,
        "include_favicon": False,
        "include_domains": [],
        "exclude_domains": [],
        "country": None
    }

    response = requests.post(url, headers=headers, json=payload, timeout=int(os.getenv("DEFAULT_SEARCH_ENGINE_TIMEOUT", "30")))

    if not response.ok:
        print(f"{response.status_code} {response.text}")
        raise Exception(f"Tavily search failed with code {response.status_code}")

    json_content = response.json()
    return json_content.get("results", [])
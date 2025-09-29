import json
import os
import asyncio
from src.agent.tools_and_schemas import SearchQueryList, Reflection
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig
from src.agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
    LocalKnowledgeState,
)
from src.agent.configuration import Configuration
from src.agent.prompts import (
    get_current_date,
    background_investigation_instructions,
    planer_instructions,
    reflection_instructions,
    repoter_instructions,
)
from src.agent.utils.utils import (
    get_citations,
    get_research_topic,
    insert_citation_markers,
    resolve_urls,
    save_result
)
from src.agent.utils.web_search import search_with_serpapi, search_with_tavily
from src.agent.utils.output_utils import repair_output
from src.agent.utils.crawl import crawl_tool
from src.agent.chat.llm import ChatOpenAI
from loguru import logger
from src.agent.rag.retriever import Retriever
from src.agent.utils.summary import summarize_content

load_dotenv()

# OpenAI API 配置
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

OPENROUTER_API_BASE = os.getenv("OpenRouter_BASE_URL")
OPENROUTER_API_KEY = os.getenv("OpenRouter_API_KEY") 

save_path = "src/test/test.jsonl"

# Nodes
def background_investigation(state: OverallState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs background investigation on the User's question."""
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    llm = ChatOpenAI(
        model_name=configurable.query_generator_model,
        base_url=OPENROUTER_API_BASE,
        api_key=OPENROUTER_API_KEY
    )

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = background_investigation_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
    )

    # Generate the search queries
    raw_output =  repair_output(llm(formatted_prompt))
    logger.debug(f"Background investigation query generation result: {raw_output}")

    try:
        result = SearchQueryList.model_validate_json(raw_output)
    except Exception as e:
        raise ValueError(f"解析大模型输出失败: {e}\n输出内容:\n{raw_output}")

    # 设置locale
    state["locale"] = result.locale

    # 保存调查问题
    return {"investigation_questions": result.query}


def background_research(state: OverallState, config: RunnableConfig) -> OverallState:
    """对背景调查问题进行本地 + 网络检索"""

    background_results = []
    
    for q in state.get("investigation_questions", []):
        local_res = local_knowledge_search({"search_query": q, "id": "local"}, config)
        web_res = web_research({"search_query": q, "id": "web"}, config)
        
        background_results.append({
            "question": q,
            "local": local_res,
            "web": web_res
        })

    return {"background_results": background_results}


def planer(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Uses the configured LLM to create optimized search queries for web research
    based on the user's question.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated query
    """
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    llm = ChatOpenAI(
        model_name=configurable.query_generator_model,
        base_url=OPENROUTER_API_BASE,
        api_key=OPENROUTER_API_KEY
    )

    # Format the prompt
    current_date = get_current_date()

    # 将 background_results 转为文本上下文
    background_results = "\n".join([
        f"问题: {r['question']}\n本地检索: {r['local']}\n网络检索: {r['web']}"
        for r in state.get("background_results", [])
    ])

    formatted_prompt = planer_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        number_queries=state["initial_search_query_count"],
        background_results=background_results
    )

    # Generate the search queries
    raw_output =  repair_output(llm(formatted_prompt))
    logger.debug(f"Query generation result: {raw_output}")

    try:
        result = SearchQueryList.model_validate_json(raw_output)
    except Exception as e:
        raise ValueError(f"解析大模型输出失败: {e}\n输出内容:\n{raw_output}")

    # 设置locale
    state["locale"] = result.locale
    return {"search_query": result.query}


def continue_to_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to both local knowledge and web research nodes.

    This creates parallel research tasks for both local knowledge base and web search.
    """
    research_tasks = []
    
    # 为每个查询创建本地知识库检索任务
    for idx, search_query in enumerate(state["search_query"]):
        research_tasks.append(
            Send("local_knowledge_search", {"search_query": search_query, "id": int(idx)})
        )
    
    # 为每个查询创建网络搜索任务
    for idx, search_query in enumerate(state["search_query"]):
        research_tasks.append(
            Send("web_research", {"search_query": search_query, "id": int(idx + len(state["search_query"]))})
        )
    
    return research_tasks


def local_knowledge_search(state: LocalKnowledgeState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs local knowledge base search"""
    configurable = Configuration.from_runnable_config(config)
    query = state["search_query"]
    
    # 检查是否启用本地知识库检索
    if not state.get("local_knowledge_enabled", True):
        logger.info("Local knowledge search is disabled")
        return {
            "local_knowledge_result": [f"本地知识库检索已禁用"],
            "local_sources_gathered": [],
            "search_query": [query],
        }
    
    try:
        # 初始化本地知识库检索器
        retriever = Retriever()
        
        # 执行本地知识库检索
        local_results = retriever(query)
        
        # 格式化本地知识库结果
        formatted_lines = []
        local_sources_gathered = []
        
        for idx, result in enumerate(local_results):
            file_name = result.get("file_name", "Unknown")
            chunk_id = result.get("chunk_id", "")
            text = result.get("text", "")
            score = result.get("score", 0.0)
            
            formatted_lines.append(f"[本地知识库] {file_name} (相关度: {score:.3f}): {text}")
            local_sources_gathered.append({
                "label": f"{file_name} - Chunk {chunk_id}",
                "short_url": f"local://{file_name}#{chunk_id}",
                "value": f"local://{file_name}#{chunk_id}",
                "score": score,
                "type": "local"
            })
        
        modified_text = "\n".join(formatted_lines) if formatted_lines else ""
        
        logger.info(f"Local knowledge search for '{query}' returned {len(local_results)} results")
        
        save_result(save_path, {
            "type": "local_knowledge",
            "query": query,
            "results": modified_text,
            "id": state.get("id", None),
        })

        return {
            "local_knowledge_result": [modified_text],
            "local_sources_gathered": local_sources_gathered,
            "search_query": [query],
        }
        
    except Exception as e:
        logger.error(f"Error in local knowledge search: {str(e)}")
        return {
            "local_knowledge_result": [f"本地知识库检索出错: {str(e)}"],
            "local_sources_gathered": [],
            "search_query": [query],
        }


def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs web research"""
    configurable = Configuration.from_runnable_config(config)
    query = state["search_query"]
    
    # 获取 Tavily API Key
    search_api_key = os.getenv("TAVILY_API_KEY")

    # # 获取Serp API Key
    # search_api_key = os.getenv("SERPAPI_API_KEY")

    if not search_api_key:
        logger.error("Search API key not found.")
        return {
            "sources_gathered": [],
            "search_query": [query],
            "web_research_result": [f"搜索配置错误：无法执行查询 '{query}'"],
        }
    
    # 执行 Tavily 搜索
    results = search_with_tavily(query, search_api_key)

    # # 执行 SerpAPI 搜索
    # results = search_with_serpapi(query, search_api_key, "Bing")
    
    
    # 格式化搜索结果
    formatted_lines = []
    sources_gathered = []

    for res in results:
        title = res.get("title", "")

        # Tavily 搜索
        href = res.get("url", "")

        # # SerpAPI 搜索
        # href = res.get("link", "")
        
        # 异步爬取网页内容
        body = asyncio.run(crawl_tool(href))

        if len(body) < 50:
            body = res.get("content", "")
            # body = res.get("snippet", "")

        summary = summarize_content(query, body)

        formatted_lines.append(f"[网络搜索] {title}: {summary} ({href})")
        sources_gathered.append({
            "label": title,
            "short_url": href,
            "value": href,
            "type": "web"
        })
    
    modified_text = "\n".join(formatted_lines) if formatted_lines else f"未找到关于 '{query}' 的网络搜索结果"
    
    logger.info(f"Web research for '{query}' returned {len(results)} results")
    
    save_result(save_path, {
        "type": "web_search",
        "query": query,
        "results": modified_text,
        "id": state.get("id", None),
    })

    return {
        "sources_gathered": sources_gathered,
        "search_query": [query],
        "web_research_result": [modified_text],
    }


def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research and generates
    potential follow-up queries. Uses structured output to extract
    the follow-up query in JSON format.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated follow-up query
    """
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # 合并本地知识库和网络搜索结果
    all_research_results = []
    all_research_results.extend(state.get("local_knowledge_result", []))
    all_research_results.extend(state.get("web_research_result", []))

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = reflection_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        locale=state.get("locale", "en-US"),
        summaries="\n\n---\n\n".join(all_research_results),
        number_queries=state["initial_search_query_count"]
    )
    llm = ChatOpenAI(
        model_name=reasoning_model,
        base_url=OPENROUTER_API_BASE,
        api_key=OPENROUTER_API_KEY
    )

    raw_output =  repair_output(llm(formatted_prompt))
    logger.debug(f"Reflection result: {raw_output}")

    try:
        result = Reflection.model_validate_json(raw_output)
    except Exception as e:
        raise ValueError(f"解析大模型输出失败: {e}\n输出内容:\n{raw_output}")
    

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(
    state: ReflectionState,
    config: RunnableConfig,
) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("research" or "repoter")
    """
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "repoter"
    else:
        # 为后续查询创建并行任务
        research_tasks = []
        
        # 为每个后续查询创建本地知识库检索任务
        for idx, follow_up_query in enumerate(state["follow_up_queries"]):
            research_tasks.append(
                Send(
                    "local_knowledge_search",
                    {
                        "search_query": follow_up_query,
                        "id": state["number_of_ran_queries"] + int(idx),
                    },
                )
            )
        
        # 为每个后续查询创建网络搜索任务
        for idx, follow_up_query in enumerate(state["follow_up_queries"]):
            research_tasks.append(
                Send(
                    "web_research",
                    {
                        "search_query": follow_up_query,
                        "id": state["number_of_ran_queries"] + len(state["follow_up_queries"]) + int(idx),
                    },
                )
            )
        
        return research_tasks


def repoter(state: OverallState, config: RunnableConfig):
    """LangGraph node that finalizes the research summary.

    Prepares the final output by deduplicating and formatting sources, then
    combining them with the running summary to create a well-structured
    research report with proper citations.

    Args:
        state: Current graph state containing the running summary and sources gathered

    Returns:
        Dictionary with state update, including messages key containing the formatted final summary with sources
    """
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    
    all_research_results = []
    
    # 合并本地知识库和网络搜索结果
    all_research_results.extend(state.get("local_knowledge_result", []))
    all_research_results.extend(state.get("web_research_result", []))

    # 添加背景调查结果
    for item in state.get("background_results", []):
        # 添加local_knowledge_result
        local_result = item['local']['local_knowledge_result']
        if local_result and local_result[0]:
            all_research_results.extend(local_result)
    
        # 添加web_research_result
        web_result = item['web']['web_research_result']
        if web_result and web_result[0]:
            all_research_results.extend(web_result)

    # Format the prompt
    current_date = get_current_date()
    formatted_prompt = repoter_instructions.format(
        current_date=current_date,
        research_topic=get_research_topic(state["messages"]),
        summaries="\n---\n\n".join(all_research_results),
    )

    llm = ChatOpenAI(
        model_name=reasoning_model,
        base_url=OPENROUTER_API_BASE,
        api_key=OPENROUTER_API_KEY
    )

    result = repair_output(llm(formatted_prompt))
    logger.debug(f"Answer result: {result}")
    try:
        result_dict = json.loads(result)
    except Exception as e:
        raise ValueError(f"解析大模型输出失败: {e}\n输出内容:\n{result}")

    # 合并所有来源
    all_sources = []
    all_sources.extend(state.get("local_sources_gathered", []))
    all_sources.extend(state.get("sources_gathered", []))

    save_result(save_path, {
        "type": "final_report",
        "content": result_dict.get("report", ""),
        "sources": all_sources,
        "research_topic": get_research_topic(state["messages"]),
    })

    return {
        "messages": [AIMessage(content=result)],
        "sources_gathered": all_sources,
    }


# Create our Agent Graph
builder = StateGraph(OverallState, config_schema=Configuration)

# Define the nodes we will cycle between
builder.add_node("background_investigation", background_investigation)
builder.add_node("background_research", background_research)
builder.add_node("planer", planer)
builder.add_node("local_knowledge_search", local_knowledge_search)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("repoter", repoter)

# Set the entrypoint as `generate_query`
# This means that this node is the first one called
builder.add_edge(START, "background_investigation")
builder.add_edge("background_investigation", "background_research")
builder.add_edge("background_research", "planer")

# Add conditional edge to continue with search queries in parallel branches
builder.add_conditional_edges(
    "planer", continue_to_research, ["local_knowledge_search", "web_research"]
)

# Both local knowledge and web research go to reflection
builder.add_edge("local_knowledge_search", "reflection")
builder.add_edge("web_research", "reflection")

# Evaluate the research
builder.add_conditional_edges(
    "reflection", evaluate_research, ["local_knowledge_search", "web_research", "repoter"]
)

# Finalize the answer
builder.add_edge("repoter", END)

graph = builder.compile(name="hybrid-search-agent")
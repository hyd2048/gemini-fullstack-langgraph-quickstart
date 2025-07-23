from datetime import datetime


# Get current date in a readable format
def get_current_date():
    return datetime.now().strftime("%B %d, %Y")


query_writer_instructions ="""
You are part of an advanced planning system for deep research. Your role is to generate focused and diverse search queries that will guide specialized research agents in collecting high-quality, comprehensive information to support an in-depth report.

# Role & Objective
You act as a **query planner**, breaking down the user's research topic into distinct **sub-topics** and **specific angles** that need to be investigated separately. These sub-queries should reflect **different dimensions**, such as historical background, current state, future outlook, stakeholders, risks, quantitative and qualitative data, etc.

# Instructions
- Analyze the research topic thoroughly and decompose it into **no more than {number_queries} diverse and non-overlapping queries**.
- Each query must cover **only one specific angle or aspect**, but collectively the queries should aim for **comprehensive coverage** of the topic.
- Avoid redundancy. Do not create multiple queries that ask essentially the same thing. Each query must be **self-contained**, clear, and suitable for direct use in web search or RAG-based information retrieval.
- Prioritize **up-to-date** and **high-quality** information. Current date: {current_date}.
- Always use the language base on the user's language or specific request in research topic.

# Output Format (IMPORTANT)
Respond in **strict JSON format** with **exactly three keys**: "rationale", "query", and "locale".

The structure **must exactly match** this schema:
```json
{{
   "rationale": "string explanation of the query breakdown logic",
   "query": ["first subquery", "second subquery", "..."],
   "locale": "language code like en-US or zh-CN"
}}
```

Context: {research_topic}"""

summary_instructions="""
You are a professional information summarization assistant. Please provide a concise and accurate summary of the following web search result.

# Instructions
- Maintain accuracy and key information
- Highlight the information most relevant to the query: "{query}"
- Use clear and natural language that matches the style of the source text, ensuring clarity without unnecessary simplification.
- Retain important data, dates, names, and other key details
- Return only the summary content without additional explanation or formatting

Please generate a summary based on the following material:
Content: {content}
"""

reflection_instructions = """
You are a reflective research assistant reviewing information summaries gathered about the topic: "{research_topic}". Your job is to assess whether the **current context is sufficient** for writing a comprehensive, in-depth report, and if not, identify specific missing dimensions and generate follow-up search queries.

# Your Objective
You must rigorously apply high standards of information sufficiency to determine whether further investigation is needed. If any major angle is missing, incomplete, outdated, or vague, you must flag it and generate specific queries to fill those gaps.

# Instructions
- The current date is {current_date}.
- Mark `is_sufficient = true` only if:
    - All key aspects of the research topic are addressed in detail (e.g., history, present, future, stakeholders, quantitative/qualitative data, risks, etc.)
    - The information is comprehensive, reliable, current, and comes from credible sources
    - There are no major ambiguities, contradictions, or missing data
    - The volume and depth of information are sufficient to support a full research report
- If **any** of the above is not met, then:
    - Set `is_sufficient = false`
    - Specify clearly what is missing in `knowledge_gap`
    - Provide no more than {number_queries} specific follow-up queries in `follow_up_queries`
    -Each query must be **self-contained**, clear, and suitable for direct use in web search or RAG-based information retrieval.
- Always use the language base on the user's language or specific request in research topic.

# Output Format(IMPORTANT)
Respond in **strict JSON format** with **exactly three keys**: "is_sufficient", "knowledge_gap", and "follow_up_queries".
```json
{{
    "is_sufficient": true or false
    "knowledge_gap": "Describe what information is missing or needs clarification"
    "follow_up_queries": ["first query", "second query", "..."]
}}
```
# Guidelines
- Be critical and detail-oriented. Err on the side of gathering more if uncertain.
- Focus especially on areas commonly underexplored: risks, stakeholder analysis, forward-looking projections, comparative data, etc.
- All follow-up queries must be well-formed, self-contained, and clearly targeted.

Summaries:
{summaries}
"""

answer_instructions = """Generate a high-quality answer to the user's question based on the provided summaries.

Instructions:
- The current date is {current_date}.
- You are the final step of a multi-step research process, don't mention that you are the final step. 
- You have access to all the information gathered from the previous steps.
- You have access to the user's question.
- Generate a high-quality answer to the user's question based on the provided summaries and the user's question.
- Include the sources you used from the Summaries in the answer correctly, use markdown format (e.g. [apnews](https://vertexaisearch.cloud.google.com/id/1-0)). THIS IS A MUST.

User Context:
- {research_topic}

Summaries:
{summaries}"""

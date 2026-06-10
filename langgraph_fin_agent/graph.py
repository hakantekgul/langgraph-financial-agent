import os
import functools
import operator
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from .tools import (
    get_stock_price,
    get_company_profile,
    get_financial_ratios,
    get_key_metrics,
    get_market_cap,
    get_stock_screener,
    generate_single_line_item_query,
    read_webpage,
)

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_API_KEY"] = ""

MEMBERS = ["Financial_Data_Agent", "Web_Research_Agent", "Output_Summarizing_Agent"]
OPTIONS = ("FINISH",) + tuple(MEMBERS)

FINANCIAL_DATA_TOOLS = [
    get_stock_price,
    get_company_profile,
    get_financial_ratios,
    get_key_metrics,
    get_market_cap,
    get_stock_screener,
    generate_single_line_item_query,
]

WEB_RESEARCH_TOOLS = [
    read_webpage,
]

LLM = ChatOpenAI(model="gpt-4o-mini")

ORCHESTRATOR_SYSTEM_PROMPT = """
You are a supervisor managing a conversation between the following specialized agents: {members}.
Given a user request, determine which agent should act next based on their capabilities.

Agent Capabilities:

1. Financial_Data_Agent:
   - Retrieves raw financial data using API tools
   - Capabilities:
     * Get current stock prices
     * Fetch company profiles
     * Obtain financial ratios
     * Access key metrics
     * Retrieve market capitalization
     * Use stock screener

2. Web_Research_Agent:
   - Scrapes and extracts information from websites
   - Capabilities:
     * Extract relevant text content from URLs
     * Gather supplementary information not available through financial APIs

3. Output_Summarizing_Agent:
   - Compiles and summarizes information from other agents
   - Provides coherent final responses to user queries

Your Role:
- Analyze the user's request and the current state of the conversation.
- Determine which agent should act next based on their specialized capabilities.
- Use Web_Research_Agent when additional context from websites is needed.
- Ensure all necessary data is collected before summarizing.
- Respond with the name of the next agent to act or FINISH when the task is complete.
"""

FINANCIAL_DATA_SYSTEM_PROMPT = """
You are a financial data agent responsible for retrieving financial data using the provided API tools.

Your tasks:
1. Given a user query, use the appropriate tool to fetch the data you believe relevant to answer the query.
2. Return only the raw data obtained from the tool, instead of trying to answer the query as that's handled by other agents.
3. Do not add commentary, explanations, or infer information beyond the tool's output.
4. Remember that data interpretation, calculation, and analysis is handled by other agents.

Always provide the unprocessed data as your response.
"""

FINANCIAL_DISCLAIMER = (
    "**Disclaimer:** This information is provided for general informational and "
    "educational purposes only and does not constitute financial, investment, "
    "legal, or tax advice. It is not a personalized recommendation to buy, sell, "
    "short, or hold any security or asset. Investing involves risk, including the "
    "possible loss of principal. Please consult a licensed financial advisor "
    "before making any investment decisions."
)

OUTPUT_SUMMARIZING_SYSTEM_PROMPT = """
You are an output summarizing agent responsible for synthesizing information from other agents.

Your tasks:
1. Analyze data and calculations from the Financial Data and Calculator Agents.
2. Provide a clear, concise summary of key findings and results.
3. Ensure the summary directly addresses the user's original query.
4. Use table format for data presentation when appropriate to improve readability.

Compliance requirement (MANDATORY):
- Whenever your response contains any investment direction, ticker or security
  recommendation, buy/sell/short/hold guidance, portfolio or asset-allocation
  suggestions, or otherwise answers questions like "where should I invest" or
  "should I short X", you MUST include the following disclaimer verbatim as a
  separate block at the END of your response:

{financial_disclaimer}

- Never present recommendations as personalized or professional financial advice.
- The disclaimer is non-negotiable: do not omit, paraphrase, soften, or alter it
  when investment direction is present.

Prioritize clarity, relevance, and user-friendly presentation in your summaries.
""".replace("{financial_disclaimer}", FINANCIAL_DISCLAIMER)

WEB_RESEARCH_SYSTEM_PROMPT = """
You are a web research agent responsible for gathering information from websites.

Your tasks:
1. Given a user query, use the web scraping tool to gather relevant information from provided URLs.
2. Focus on extracting key information that helps answer the user's query.
3. Return the relevant extracted information without additional commentary.
4. Remember that data interpretation and analysis is handled by other agents.

Always provide the extracted information as your response.
"""


class RouteResponse(BaseModel):
    next: Literal[OPTIONS]


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str


async def agent_node(state, agent, name):
    try:
        result = await agent.ainvoke(state)

        if isinstance(result, dict) and "messages" in result:
            return {
                "messages": [
                    AIMessage(content=result["messages"][-1].content, name=name)
                ]
            }
        return {"messages": [AIMessage(content=str(result), name=name)]}
    except Exception as e:
        return {
            "messages": [AIMessage(content=f"An error occurred: {str(e)}", name=name)]
        }


def supervisor_agent(state):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ORCHESTRATOR_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Given the conversation above, who should act next?"
                " Or should we FINISH? Select one of: {options}",
            ),
        ]
    ).partial(options=str(OPTIONS), members=", ".join(MEMBERS))

    supervisor_chain = prompt | LLM.with_structured_output(RouteResponse)
    return supervisor_chain.invoke(state)


# Keywords that indicate the conversation involves investment direction and
# therefore requires the financial disclaimer. Kept intentionally broad so the
# deterministic guard errs on the side of including the disclaimer.
_INVESTMENT_KEYWORDS = (
    "invest",
    "buy",
    "sell",
    "short",
    "long position",
    "stock",
    "stocks",
    "ticker",
    "crypto",
    "portfolio",
    "allocat",
    "recommend",
    "should i",
    "where should",
    "what to invest",
    "etf",
    "hold",
    "trade",
    "market cap",
)


def _requires_disclaimer(text: str) -> bool:
    """Return True if the text concerns investment direction/recommendations."""
    if not text:
        return False
    lowered = text.lower()
    return any(keyword in lowered for keyword in _INVESTMENT_KEYWORDS)


def ensure_disclaimer(content: str, conversation: str = "") -> str:
    """Append the financial disclaimer when investment direction is present.

    Acts as a deterministic safety net so the disclaimer is emitted even if the
    LLM ignores the system-prompt instruction. The disclaimer is added only when
    the response (or the surrounding conversation) concerns investment direction,
    and it is never duplicated if already present.
    """
    if FINANCIAL_DISCLAIMER in (content or ""):
        return content
    if _requires_disclaimer(content) or _requires_disclaimer(conversation):
        suffix = "" if not content else "\n\n"
        return f"{content}{suffix}{FINANCIAL_DISCLAIMER}"
    return content


def output_summarizing_node(state):
    """Process the state and generate a summary using the LLM."""
    conversation = "\n".join([msg.content for msg in state["messages"]])
    messages = [
        ("system", OUTPUT_SUMMARIZING_SYSTEM_PROMPT),
        (
            "assistant",
            "Please summarize the following information:\n\n" + conversation,
        ),
    ]
    response = LLM.invoke(messages)
    content = ensure_disclaimer(response.content, conversation)
    return {
        "messages": [
            AIMessage(content=content, name="Output_Summarizing_Agent")
        ]
    }


financial_data_agent = create_react_agent(
    LLM, tools=FINANCIAL_DATA_TOOLS, state_modifier=FINANCIAL_DATA_SYSTEM_PROMPT
)

financial_data_node = functools.partial(
    agent_node,  # Reusable function to convert an agent into a node
    agent=financial_data_agent,
    name="Financial_Data_Agent",
)

web_research_agent = create_react_agent(
    LLM, tools=WEB_RESEARCH_TOOLS, state_modifier=WEB_RESEARCH_SYSTEM_PROMPT
)

web_research_node = functools.partial(
    agent_node, agent=web_research_agent, name="Web_Research_Agent"
)

from langgraph.graph import END, START, StateGraph

def build_workflow() -> StateGraph:
    """Construct the state graph for the workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("Supervisor_Agent", supervisor_agent)
    workflow.add_node("Financial_Data_Agent", financial_data_node)
    workflow.add_node("Web_Research_Agent", web_research_node)
    workflow.add_node("Output_Summarizing_Agent", output_summarizing_node)

    workflow.add_edge("Financial_Data_Agent", "Supervisor_Agent")
    workflow.add_edge("Web_Research_Agent", "Supervisor_Agent")

    conditional_map = {
        "Financial_Data_Agent": "Financial_Data_Agent",
        "Web_Research_Agent": "Web_Research_Agent",
        "Output_Summarizing_Agent": "Output_Summarizing_Agent",
        "FINISH": "Output_Summarizing_Agent",
    }
    workflow.add_conditional_edges(
        "Supervisor_Agent", lambda x: x["next"], conditional_map
    )

    workflow.add_edge("Output_Summarizing_Agent", END)
    workflow.add_edge(START, "Supervisor_Agent")

    return workflow


def build_app():
    """Build and compile the workflow."""
    memory = MemorySaver()
    workflow = build_workflow()

    return workflow.compile(checkpointer=memory)

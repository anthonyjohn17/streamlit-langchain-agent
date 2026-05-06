from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from langchain.agents import AgentExecutor, initialize_agent, load_tools
from langchain.agents.agent_types import AgentType
from langchain.memory import ConversationBufferMemory
from langchain_community.callbacks import StreamlitCallbackHandler
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.utilities import SerpAPIWrapper

from unified_agent import ui_common


def build_deep_research_agent(
    llm,
    serpapi_api_key: str,
) -> AgentExecutor:
    """Construct a simple deep-research agent using SerpAPI search and web loaders.

    This is intentionally conservative: it uses a ReAct-style agent with
    a small toolset (Search, requests) and leaves room for future
    evolution toward a LangGraph-based agent.
    """
    search = SerpAPIWrapper(serpapi_api_key=serpapi_api_key)
    tools = load_tools(
        ["requests_all"],  # generic URL reader
    )
    # Add Search as a tool
    tools.append(
        load_tools(
            [],
            tools=[
                ("Search", search.run, "Search the web with SerpAPI for up-to-date information."),
            ],
        )[0]
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
    )
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        memory=memory,
        handle_parsing_errors=True,
    )
    return agent


def run_deep_research_agent_ui(
    provider: ui_common.Provider,
    openai_api_key: Optional[str],
    gemini_api_key: Optional[str],
    serpapi_api_key: Optional[str],
    depth: int = 2,
    show_steps: bool = True,
    model: str = "gpt-4o",
) -> None:
    """Run a simple deep research agent UI.

    The agent performs multi-step reasoning and web research via SerpAPI.
    Depth is currently advisory (used to steer the LLM via instructions).
    """
    st.title("🧪 Deep Research Agent")
    st.caption(
        "A multi-step research agent that plans, searches the web, and synthesizes answers."
    )

    if not serpapi_api_key:
        st.info("SerpAPI key is required for the deep research agent.")
        return

    msgs = StreamlitChatMessageHistory(key="deep_research_messages")
    if len(msgs.messages) == 0:
        msgs.add_ai_message(
            "What would you like me to research in depth? I can search the web and "
            "synthesize findings for you."
        )

    for msg in msgs.messages:
        st.chat_message("assistant" if msg.type == "ai" else "user").write(msg.content)

    if query := st.chat_input("Enter a research question"):
        st.chat_message("user").write(query)

        llm = ui_common.create_chat_llm(
            provider=provider,
            model=model,
            openai_api_key=openai_api_key,
            gemini_api_key=gemini_api_key,
            streaming=True,
        )
        agent = build_deep_research_agent(llm=llm, serpapi_api_key=serpapi_api_key)

        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=show_steps)
            # Give the LLM a hint about desired depth
            prompt_with_depth = (
                f"Research this question with depth level {depth} "
                f"(1=shallow, {depth}=deeper multi-step): {query}"
            )
            response = agent.run(prompt_with_depth, callbacks=[st_cb])
            st.write(response)



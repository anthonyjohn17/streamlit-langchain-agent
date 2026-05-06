from typing import Dict, Tuple

import streamlit as st

from unified_agent import ui_common
from streamlit_agent.basic_streaming import run_basic_streaming_ui
from streamlit_agent.basic_memory import run_basic_memory_ui
from streamlit_agent.minimal_agent import run_minimal_agent_ui
from streamlit_agent.search_and_chat import run_search_and_chat_ui
from streamlit_agent.chat_with_documents import run_chat_with_documents_ui
from unified_agent.deep_research_agent import run_deep_research_agent_ui  # type: ignore


AGENTS: Dict[str, Tuple[str, str]] = {
    "basic_streaming": ("Basic Streaming Chat", "Minimal streaming chat over an LLM."),
    "basic_memory": (
        "Basic Memory Chat",
        "Chat with persistent memory using StreamlitChatMessageHistory.",
    ),
    "minimal_agent": (
        "Minimal ReAct Agent",
        "A minimal ReAct-style agent with web search tools.",
    ),
    "search_and_chat": (
        "Search & Chat (SerpAPI)",
        "Conversational agent that uses SerpAPI search with memory and tool traces.",
    ),
    "chat_with_documents": (
        "Chat with Documents",
        "Ask questions over your uploaded PDF documents.",
    ),
    "deep_research": (
        "Deep Research Agent",
        "Multi-step research agent that plans, searches, and synthesizes results.",
    ),
}


def main() -> None:
    st.set_page_config(page_title="LangChain Agents Hub", page_icon="🦜", layout="wide")

    st.sidebar.title("LangChain Agents Hub")

    # Agent selection
    agent_key = st.sidebar.selectbox(
        "Choose an agent",
        options=list(AGENTS.keys()),
        format_func=lambda k: AGENTS[k][0],
    )

    # Provider and model selection
    provider_label = st.sidebar.radio("LLM Provider", options=["OpenAI", "Gemini"])
    provider: ui_common.Provider = "openai" if provider_label == "OpenAI" else "gemini"

    if provider == "openai":
        model = st.sidebar.selectbox(
            "OpenAI model",
            options=["gpt-3.5-turbo", "gpt-4o"],
            index=0,
        )
    else:
        model = st.sidebar.selectbox(
            "Gemini model",
            options=["gemini-1.5-flash", "gemini-1.5-pro"],
            index=0,
        )

    # API keys
    openai_key = ui_common.get_openai_api_key() if provider == "openai" else None
    gemini_key = ui_common.get_gemini_api_key(optional=provider != "gemini")

    # SerpAPI key is needed for search & chat and deep research
    serpapi_required = agent_key in {"search_and_chat", "deep_research"}
    serpapi_key = ui_common.get_serpapi_api_key(required=serpapi_required)

    # Per-agent options
    show_steps = False
    depth = 2
    uploaded_files = None

    if agent_key in {"search_and_chat", "deep_research"}:
        show_steps = st.sidebar.checkbox("Show intermediate steps", value=True)

    if agent_key == "chat_with_documents":
        uploaded_files = st.sidebar.file_uploader(
            label="Upload PDF files", type=["pdf"], accept_multiple_files=True
        )

    if agent_key == "deep_research":
        depth = st.sidebar.slider("Research depth", min_value=1, max_value=5, value=2)

    # Main header
    title, description = AGENTS[agent_key]
    st.header(title)
    st.caption(description)

    # Dispatch to the selected agent UI
    if agent_key == "basic_streaming":
        run_basic_streaming_ui(
            provider=provider,
            openai_api_key=openai_key,
            gemini_api_key=gemini_key,
            model=model,
        )
    elif agent_key == "basic_memory":
        run_basic_memory_ui(
            provider=provider,
            openai_api_key=openai_key,
            gemini_api_key=gemini_key,
            model=model,
        )
    elif agent_key == "minimal_agent":
        # Minimal agent currently supports OpenAI only.
        if provider != "openai":
            st.info(
                "The minimal agent currently supports OpenAI only. "
                "Switch provider to OpenAI to use this agent."
            )
        else:
            run_minimal_agent_ui(openai_api_key=openai_key, model=model)
    elif agent_key == "search_and_chat":
        run_search_and_chat_ui(
            provider=provider,
            openai_api_key=openai_key,
            gemini_api_key=gemini_key,
            serpapi_api_key=serpapi_key,
            show_steps=show_steps,
            model=model,
        )
    elif agent_key == "chat_with_documents":
        run_chat_with_documents_ui(
            provider=provider,
            openai_api_key=openai_key,
            gemini_api_key=gemini_key,
            uploaded_files=uploaded_files or [],
            model=model,
        )
    elif agent_key == "deep_research":
        run_deep_research_agent_ui(
            provider=provider,
            openai_api_key=openai_key,
            gemini_api_key=gemini_key,
            serpapi_api_key=serpapi_key,
            depth=depth,
            show_steps=show_steps,
            model=model,
        )


if __name__ == "__main__":
    main()



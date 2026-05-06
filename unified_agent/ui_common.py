from typing import Any, Dict, Iterable, List, Literal, Optional

import streamlit as st
from langchain_core.language_models import BaseLanguageModel
from langchain_openai import ChatOpenAI

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - optional dependency
    ChatGoogleGenerativeAI = None  # type: ignore[misc,assignment]


Provider = Literal["openai", "gemini"]


def get_openai_api_key() -> str:
    """Fetch OpenAI API key from secrets or sidebar, or stop the app with a message."""
    if "OPENAI_API_KEY" in st.secrets:
        key = st.secrets["OPENAI_API_KEY"]
    else:
        key = st.sidebar.text_input("OpenAI API Key", type="password")

    if not key:
        st.info("Please provide your OpenAI API key to continue.")
        st.stop()
    return str(key)


def get_gemini_api_key(optional: bool = True) -> Optional[str]:
    """Fetch Gemini API key from secrets or sidebar.

    If optional is False and no key is provided, the app will stop.
    """
    key = st.secrets.get("GEMINI_API_KEY") or st.sidebar.text_input(
        "Gemini API Key", type="password"
    )
    if not key and not optional:
        st.info("Please provide your Gemini API key or switch provider.")
        st.stop()
    return str(key) if key else None


def get_serpapi_api_key(required: bool = False) -> Optional[str]:
    """Fetch SerpAPI key from secrets or sidebar.

    If required is True and no key is provided, the app will stop.
    """
    key = st.secrets.get("SERPAPI_API_KEY") or st.sidebar.text_input(
        "SerpAPI API Key", type="password"
    )
    if not key and required:
        st.warning("SerpAPI API key is required for this agent.")
        st.stop()
    return str(key) if key else None


def create_chat_llm(
    provider: Provider,
    model: str,
    openai_api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    **kwargs: Any,
) -> BaseLanguageModel:
    """Create a chat LLM for the given provider and model.

    This centralizes provider-specific initialization so agent modules
    can stay focused on their chain / tool wiring.
    """
    if provider == "openai":
        if not openai_api_key:
            raise ValueError("OpenAI API key required for OpenAI provider.")
        return ChatOpenAI(model_name=model, api_key=openai_api_key, **kwargs)

    if provider == "gemini":
        if ChatGoogleGenerativeAI is None:
            raise ImportError(
                "Gemini provider selected, but 'langchain-google-genai' is not installed. "
                "Install it with `pip install langchain-google-genai` (or add it via Poetry) "
                "or switch the provider to OpenAI."
            )
        if not gemini_api_key:
            raise ValueError("Gemini API key required for Gemini provider.")
        # temperature / other kwargs are passed through
        return ChatGoogleGenerativeAI(model=model, google_api_key=gemini_api_key, **kwargs)

    raise ValueError(f"Unknown provider: {provider}")


def init_plain_chat_history(
    key: str,
    initial_ai_message: str,
) -> List[Dict[str, str]]:
    """Initialize a simple list-of-dicts chat history in session_state."""
    if key not in st.session_state or not st.session_state[key]:
        st.session_state[key] = [{"role": "assistant", "content": initial_ai_message}]
    return st.session_state[key]


def render_plain_chat_history(
    messages: Iterable[Dict[str, str]],
    avatars: Optional[Dict[str, str]] = None,
) -> None:
    """Render plain chat history where each message is a dict with role/content."""
    avatars = avatars or {"user": "user", "assistant": "assistant"}
    for msg in messages:
        role = msg.get("role", "assistant")
        avatar_role = avatars.get(role, role)
        st.chat_message(avatar_role).write(msg.get("content", ""))


def render_streamlit_message_history(
    msgs: Any,
    avatars: Optional[Dict[str, str]] = None,
) -> None:
    """Render messages from a StreamlitChatMessageHistory-like object."""
    avatars = avatars or {"human": "user", "ai": "assistant"}
    for msg in msgs.messages:
        avatar = avatars.get(getattr(msg, "type", "ai"), "assistant")
        st.chat_message(avatar).write(getattr(msg, "content", ""))


def render_intermediate_steps(
    steps_by_index: Dict[str, List[Any]],
) -> None:
    """Render intermediate agent/tool steps using a consistent style.

    Expects a mapping from message index (as string) to a list of
    (agent_action, observation) tuples, as produced by AgentExecutor with
    return_intermediate_steps=True.
    """
    for idx_str, steps in steps_by_index.items():
        for step in steps:
            if not step or len(step) < 2:
                continue
            action, observation = step[0], step[1]
            tool_name = getattr(action, "tool", None)
            tool_input = getattr(action, "tool_input", None)
            log = getattr(action, "log", None)
            if tool_name == "_Exception":
                continue
            label = f"**{tool_name}**: {tool_input}" if tool_name else "Tool step"
            with st.status(label, state="complete"):
                if log:
                    st.write(log)
                st.write(observation)


def render_retrieval_context(documents: Iterable[Any]) -> None:
    """Render retrieval context documents in a consistent way."""
    with st.status("**Context Retrieval**", state="complete") as status:
        for idx, doc in enumerate(documents):
            source = getattr(doc, "metadata", {}).get("source", "unknown")
            source_name = source.split("/")[-1]
            status.write(f"**Document {idx} from {source_name}**")
            status.markdown(getattr(doc, "page_content", ""))



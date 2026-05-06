from typing import Optional

import streamlit as st
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import ChatMessage

from unified_agent import ui_common


class StreamHandler(BaseCallbackHandler):
    def __init__(self, container, initial_text: str = ""):
        self.container = container
        self.text = initial_text

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)


def run_basic_streaming_ui(
    provider: ui_common.Provider,
    openai_api_key: Optional[str],
    gemini_api_key: Optional[str],
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.0,
) -> None:
    """Run the basic streaming chat UI.

    This keeps the original behavior but allows the unified app to control
    provider, model, and API keys.
    """
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            ChatMessage(role="assistant", content="How can I help you?")
        ]

    for msg in st.session_state.messages:
        st.chat_message(msg.role).write(msg.content)

    if prompt := st.chat_input():
        st.session_state.messages.append(ChatMessage(role="user", content=prompt))
        st.chat_message("user").write(prompt)

        with st.chat_message("assistant"):
            stream_handler = StreamHandler(st.empty())
            llm = ui_common.create_chat_llm(
                provider=provider,
                model=model,
                openai_api_key=openai_api_key,
                gemini_api_key=gemini_api_key,
                streaming=True,
                temperature=temperature,
                callbacks=[stream_handler],
            )
            response = llm.invoke(st.session_state.messages)
            st.session_state.messages.append(
                ChatMessage(role="assistant", content=response.content)
            )


if __name__ == "__main__":
    # Standalone usage: default to OpenAI with sidebar/secret-based key
    provider: ui_common.Provider = "openai"
    openai_key = ui_common.get_openai_api_key()
    gemini_key = ui_common.get_gemini_api_key(optional=True)
    run_basic_streaming_ui(
        provider=provider,
        openai_api_key=openai_key,
        gemini_api_key=gemini_key,
    )

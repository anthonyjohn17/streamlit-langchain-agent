from typing import Optional

import streamlit as st
from langchain.agents import AgentType, initialize_agent, load_tools
from langchain.callbacks import StreamlitCallbackHandler
from langchain_openai import OpenAI

from unified_agent import ui_common


def run_minimal_agent_ui(
    openai_api_key: Optional[str],
    model: str = "gpt-3.5-turbo-instruct",
) -> None:
    """Run the minimal ReAct-style agent UI.

    This agent currently supports OpenAI only, as it uses the completion-style
    OpenAI LLM rather than a chat model.
    """
    llm = OpenAI(temperature=0, streaming=True, openai_api_key=openai_api_key)
    tools = load_tools(["ddg-search"])
    agent = initialize_agent(
        tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
    )

    if prompt := st.chat_input():
        st.chat_message("user").write(prompt)
        with st.chat_message("assistant"):
            st_callback = StreamlitCallbackHandler(st.container())
            response = agent.run(prompt, callbacks=[st_callback])
            st.write(response)


if __name__ == "__main__":
    # Standalone usage: OpenAI only for this legacy-style agent.
    openai_key = ui_common.get_openai_api_key()
    run_minimal_agent_ui(openai_api_key=openai_key)

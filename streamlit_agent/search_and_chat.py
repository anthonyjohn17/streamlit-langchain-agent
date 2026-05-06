from typing import Optional

import streamlit as st
from langchain.agents import AgentExecutor, ConversationalChatAgent
from langchain.memory import ConversationBufferMemory
from langchain_community.callbacks import StreamlitCallbackHandler
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.tools import Tool
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.runnables import RunnableConfig

from unified_agent import ui_common


def run_search_and_chat_ui(
    provider: ui_common.Provider,
    openai_api_key: Optional[str],
    gemini_api_key: Optional[str],
    serpapi_api_key: Optional[str],
    show_steps: bool = True,
    model: str = "gpt-3.5-turbo",
) -> None:
    """Run the chat-with-search UI using SerpAPI and a conversational agent."""
    st.title("🦜 LangChain: Chat with search")

    msgs = StreamlitChatMessageHistory()
    memory = ConversationBufferMemory(
        chat_memory=msgs,
        return_messages=True,
        memory_key="chat_history",
        output_key="output",
    )
    if len(msgs.messages) == 0 or st.sidebar.button("Reset chat history"):
        msgs.clear()
        msgs.add_ai_message("How can I help you?")
        st.session_state.steps = {}

    avatars = {"human": "user", "ai": "assistant"}
    for idx, msg in enumerate(msgs.messages):
        with st.chat_message(avatars[msg.type]):
            if show_steps:
                for step in st.session_state.get("steps", {}).get(str(idx), []):
                    if step[0].tool == "_Exception":
                        continue
                    with st.status(
                        f"**{step[0].tool}**: {step[0].tool_input}", state="complete"
                    ):
                        st.write(step[0].log)
                        st.write(step[1])
            st.write(msg.content)

    if prompt := st.chat_input(
        placeholder="Who won the Women's U.S. Open in 2018?",
    ):
        st.chat_message("user").write(prompt)

        llm = ui_common.create_chat_llm(
            provider=provider,
            model=model,
            openai_api_key=openai_api_key,
            gemini_api_key=gemini_api_key,
            streaming=True,
        )

        search = SerpAPIWrapper(serpapi_api_key=serpapi_api_key)
        tools = [
            Tool(
                name="Search",
                func=search.run,
                description="Useful for answering questions about current events or the web.",
            )
        ]
        chat_agent = ConversationalChatAgent.from_llm_and_tools(llm=llm, tools=tools)
        executor = AgentExecutor.from_agent_and_tools(
            agent=chat_agent,
            tools=tools,
            memory=memory,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
        )
        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            cfg = RunnableConfig()
            cfg["callbacks"] = [st_cb]
            response = executor.invoke(prompt, cfg)
            st.write(response["output"])
            if "steps" not in st.session_state:
                st.session_state.steps = {}
            st.session_state.steps[str(len(msgs.messages) - 1)] = response[
                "intermediate_steps"
            ]


if __name__ == "__main__":
    st.set_page_config(page_title="LangChain: Chat with search", page_icon="🦜")
    provider: ui_common.Provider = "openai"
    openai_key = ui_common.get_openai_api_key()
    gemini_key = ui_common.get_gemini_api_key(optional=True)
    serpapi_key = ui_common.get_serpapi_api_key(required=True)
    run_search_and_chat_ui(
        provider=provider,
        openai_api_key=openai_key,
        gemini_api_key=gemini_key,
        serpapi_api_key=serpapi_key,
    )

from typing import Optional

import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from unified_agent import ui_common


def run_basic_memory_ui(
    provider: ui_common.Provider,
    openai_api_key: Optional[str],
    gemini_api_key: Optional[str],
    model: str = "gpt-3.5-turbo",
) -> None:
    """Run the basic memory chat UI using StreamlitChatMessageHistory."""
    st.title("📖 StreamlitChatMessageHistory")

    # Set up memory
    msgs = StreamlitChatMessageHistory(key="langchain_messages")
    if len(msgs.messages) == 0:
        msgs.add_ai_message("How can I help you?")

    view_messages = st.expander("View the message contents in session state")

    # Set up the LangChain, passing in Message History
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an AI chatbot having a conversation with a human."),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )

    llm = ui_common.create_chat_llm(
        provider=provider,
        model=model,
        openai_api_key=openai_api_key,
        gemini_api_key=gemini_api_key,
    )
    chain = prompt | llm
    chain_with_history = RunnableWithMessageHistory(
        chain,
        lambda session_id: msgs,
        input_messages_key="question",
        history_messages_key="history",
    )

    # Render current messages from StreamlitChatMessageHistory
    for msg in msgs.messages:
        st.chat_message(msg.type).write(msg.content)

    # If user inputs a new prompt, generate and draw a new response
    if user_prompt := st.chat_input():
        st.chat_message("human").write(user_prompt)
        # Note: new messages are saved to history automatically by Langchain during run
        config = {"configurable": {"session_id": "any"}}
        response = chain_with_history.invoke({"question": user_prompt}, config)
        st.chat_message("ai").write(response.content)

    # Draw the messages at the end, so newly generated ones show up immediately
    with view_messages:
        """
        Message History initialized with:
        ```python
        msgs = StreamlitChatMessageHistory(key="langchain_messages")
        ```

        Contents of `st.session_state.langchain_messages`:
        """
        view_messages.json(st.session_state.langchain_messages)


if __name__ == "__main__":
    st.set_page_config(page_title="StreamlitChatMessageHistory", page_icon="📖")
    provider: ui_common.Provider = "openai"
    openai_key = ui_common.get_openai_api_key()
    gemini_key = ui_common.get_gemini_api_key(optional=True)
    run_basic_memory_ui(
        provider=provider,
        openai_api_key=openai_key,
        gemini_api_key=gemini_key,
    )

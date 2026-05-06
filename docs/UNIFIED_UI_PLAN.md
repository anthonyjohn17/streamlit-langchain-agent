## Unified UI Plan for Streamlit LangChain Agents

*Portfolio fork maintained by [John Anthony](https://github.com/anthonyjohn17).*

This document describes a detailed plan to build a unified, modern UI experience for a subset of agents in this repository while making **minimal changes to the underlying agent logic and architecture**.

Target agents for the unified app:

- `basic_streaming.py`
- `basic_memory.py`
- `minimal_agent.py`
- `search_and_chat.py` (migrate from DuckDuckGo to **SerpAPI**)
- `chat_with_documents.py`
- New **Deep Research agent** (inspired by deep agents and LangGraph patterns, e.g. [`langchain-ai/deep-agents-ui`](https://github.com/langchain-ai/deep-agents-ui))

The unified app will sit on top of these agents, providing consistent layout, configuration, and UX, while reusing their LangChain logic as-is wherever possible.

---

## 1. Current Architecture Overview

This repo is a collection of **standalone Streamlit apps**, each demonstrating specific LangChain patterns:

- Each file in `streamlit_agent/` is an entrypoint: run via `streamlit run streamlit_agent/<file>.py`.
- Apps illustrate:
  - Basic streaming LLM chat
  - Conversation memory (`StreamlitChatMessageHistory`, `RunnableWithMessageHistory`)
  - Different agent types and tools (search, math, SQL, etc.)
  - RAG over PDFs
  - Simple feedback integration (LangSmith)

Dependencies are managed by Poetry via `pyproject.toml` (LangChain, Streamlit, OpenAI, DuckDuckGo, embeddings, vectorstores, etc.).

### 1.1 Relevant Agents and Apps

- **`basic_streaming.py`**
  - Minimal streaming chat using `ChatOpenAI` (`langchain_openai`).
  - Custom `StreamHandler` subclass of `BaseCallbackHandler` streams tokens into an `st.empty()` container.
  - Chat state in `st.session_state["messages"]` (list of `ChatMessage`).
  - OpenAI API key collected in the sidebar.

- **`basic_memory.py`**
  - Uses `StreamlitChatMessageHistory` + `RunnableWithMessageHistory`.
  - Prompt built with `ChatPromptTemplate` and `MessagesPlaceholder("history")`.
  - OpenAI API key from `st.secrets` or sidebar input.
  - Page config and title are set; includes explanatory markdown and an expander to show session state contents.

- **`minimal_agent.py`**
  - Uses `OpenAI(temperature=0, streaming=True)` from `langchain.llms`.
  - Tools loaded via `load_tools(["ddg-search"])` and `initialize_agent` with `AgentType.ZERO_SHOT_REACT_DESCRIPTION`.
  - `StreamlitCallbackHandler` used to show intermediate reasoning.
  - Very minimal UI: `st.chat_input` + simple chat rendering.

- **`search_and_chat.py`**
  - Conversational agent with:
    - `StreamlitChatMessageHistory`
    - `ConversationBufferMemory` (`chat_history` / `output` keys)
    - `DuckDuckGoSearchRun` as a search tool
  - Uses `ConversationalChatAgent` + `AgentExecutor`, returning intermediate steps.
  - Intermediate steps stored in `st.session_state["steps"]` and rendered with `st.status` blocks under each assistant message.
  - Sidebar: OpenAI API key input and reset chat button.

- **`chat_with_documents.py`**
  - RAG-style app:
    - PDF upload from sidebar.
    - Cached `configure_retriever(uploaded_files)` that:
      - Uses `PyPDFLoader`
      - Splits text with `RecursiveCharacterTextSplitter`
      - Embeds with `HuggingFaceEmbeddings`
      - Stores in `DocArrayInMemorySearch`
    - Exposes retriever via `.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 4})`.
  - Uses `StreamlitChatMessageHistory` + `ConversationBufferMemory`.
  - `ConversationalRetrievalChain.from_llm` for QA.
  - Custom callbacks:
    - `StreamHandler` for streaming tokens (with special handling to ignore rephrased-questions tokens).
    - `PrintRetrievalHandler` to show retrieved context in a status block.

- **Deep research agent (to be created)**
  - Planned agent using:
    - A search tool (SerpAPI) for multi-step research.
    - Planning, iterative querying, and synthesis.
  - Conceptually similar to patterns explored in LangGraph-based deep agents and UIs like [`langchain-ai/deep-agents-ui`](https://github.com/langchain-ai/deep-agents-ui), but implemented as a Streamlit app within this repo.

### 1.2 Other Supporting Components

- **`mrkl_demo.py`**
  - ReAct-style MRKL agent using:
    - `OpenAI` LLM (streaming)
    - DuckDuckGo search
    - Math and SQL tools over the `Chinook.db` database
  - Uses `StreamlitCallbackHandler` and a mechanism to replay pre-recorded sessions (from `runs/*.pickle`) using:
    - `callbacks/capturing_callback_handler.py`
    - `clear_results.py`

- **`callbacks/capturing_callback_handler.py`**
  - Provides `CapturingCallbackHandler` to record callback events and `playback_callbacks` to replay them.

- **`clear_results.py`**
  - Implements a small state machine (`DirtyState`) to force clearing old output on reruns.

- **`simple_feedback.py`**
  - Demonstrates LangSmith tracing and feedback (`LangChainTracer`, `RunCollectorCallbackHandler`, `streamlit-feedback`).

- **`chat_pandas_df.py` / `chat_with_sql_db.py`**
  - Additional specialized apps; not initially targeted by the unified UI, but they share similar patterns:
    - Sidebar API key.
    - Chat history in `st.session_state["messages"]`.
    - Use of `StreamlitCallbackHandler` to show tool/agent steps.

---

## 2. Unified UI Goals and Constraints

### 2.1 Goals

- Provide a **single, coherent UI experience** across the six target agents:
  - `basic_streaming`
  - `basic_memory`
  - `minimal_agent`
  - `search_and_chat` (with SerpAPI)
  - `chat_with_documents`
  - `deep_research_agent` (new)
- Minimize disruptions to:
  - **Agent logic** (LLM instantiation, memory wiring, tools, retrievers).
  - **LangChain graph structure** (prompting, agent types, chains).
- Centralize:
  - App-level configuration (API keys, shared options).
  - Layout (page config, chat layout, avatars).
  - Debug/observability features (intermediate steps, retrieved context).

### 2.2 Constraints / Non-Goals

- Do **not** do a wholesale upgrade to new LangChain APIs or change model families beyond what is strictly required.
- Do **not** change the functional behavior of the agents unless:
  - Required for SerpAPI integration, or
  - Required to make the agent pluggable into the unified UI.
- Preserve existing entrypoints for backward compatibility:
  - Each script should still be runnable independently (`streamlit run streamlit_agent/basic_streaming.py` etc.).

---

## 3. Unified UI Architecture

### 3.1 New Main Unified App

Create a new entrypoint (e.g. `streamlit_agent/multi_agent_app.py`) that:

- Calls `st.set_page_config(...)` once at the top:
  - Title: “LangChain Agents Hub” (or similar).
  - Icon: consistent emoji (e.g. 🦜).
  - Layout: `wide`.
- Defines a **sidebar** with:
  - **Agent selector**:
    - `selectbox` listing the six agents by friendly names.
  - **Global credentials**:
    - OpenAI API key:
      - Prefer `st.secrets["OPENAI_API_KEY"]`.
      - Fallback to a `text_input` with type `"password"`.
    - SerpAPI API key:
      - Prefer `st.secrets["SERPAPI_API_KEY"]`.
      - Fallback to a `text_input`.
  - **Per-agent configuration**, shown conditionally based on the selected agent:
    - For `chat_with_documents`:
      - PDF upload widget.
      - Optional chunk size / overlap / k / fetch_k tweaks.
    - For `search_and_chat` and `deep_research_agent`:
      - Toggle to show/hide intermediate steps.
      - Optional “max steps” or “depth” slider.
    - For `basic_streaming` / `basic_memory`:
      - Optional temperature / model selector.

- Defines the **main content area**:
  - **Header section**:
    - Agent name, short summary, and icon.
  - **Chat section**:
    - Shared chat rendering function (same avatar mapping, spacing, etc.).
    - `st.chat_input` at the bottom of the page.
  - **Auxiliary panels**:
    - A consistent location for:
      - Tool/agent intermediate steps (via `st.status` or expandable sections).
      - Retrieval context (documents, sources).

This new app will **delegate** to per-agent UI functions that encapsulate their logic and UI wiring, but within the unified layout.

### 3.2 Shared UI Utilities Module

Add a new module, e.g. `streamlit_agent/ui_common.py`, responsible for:

#### 3.2.1 Credential Helpers

- `get_openai_api_key() -> str`:
  - Checks `st.secrets.get("OPENAI_API_KEY")`.
  - If absent, renders a sidebar password input.
  - If still absent, shows a standardized info/warning and calls `st.stop()`.

- `get_serpapi_api_key() -> str | None`:
  - Checks `st.secrets.get("SERPAPI_API_KEY")`.
  - If absent, optionally renders a sidebar password input for SerpAPI.
  - Returns `None` if not set, allowing the caller to decide whether the agent is usable without it.

#### 3.2.2 Chat History and Rendering Helpers

- Functions to initialize and render chat history in a consistent way:
  - `init_plain_chat_history(key: str, initial_ai_message: str) -> list[dict]`:
    - Initializes `st.session_state[key]` as a list of `{ "role": ..., "content": ... }` dicts if empty.
  - `render_plain_chat_history(messages, avatars)`:
    - Loops over messages and calls `st.chat_message(avatars[msg["role"]]).write(msg["content"])`.
  - Similar helpers for `StreamlitChatMessageHistory`:
    - `render_streamlit_message_history(msgs, avatars)`:
      - Loops over `msgs.messages` and calls `st.chat_message(avatars[msg.type]).write(msg.content)`.

These helpers centralize UI decisions (avatars, spacing, etc.), without altering how the underlying message stores behave.

#### 3.2.3 Intermediate Steps / Context Rendering

- Helper to render intermediate steps in a consistent style:
  - Given a list of `(agent_action, observation)` pairs, renders them using `st.status` or expanders.
- Helper to render retrieval context:
  - Standardizes labels (`"Context Retrieval"`, `"Document N from <source>"`), potentially leveraging the existing `PrintRetrievalHandler` style.

---

## 4. Refactor Strategy: Keep Agent Logic Intact

To avoid changing agents’ logic, treat each agent file as a **module with a single exported UI function**, and have the unified app import and call those functions.

### 4.1 Per-Agent UI Entry Functions

For each targeted agent, introduce a function:

```python
def run_basic_streaming_ui(
    openai_api_key: str,
    # optional: container or other config
) -> None:
    ...
```

Similar patterns:

- `run_basic_memory_ui(openai_api_key: str, ...)`
- `run_minimal_agent_ui(openai_api_key: str, ...)`
- `run_search_and_chat_ui(openai_api_key: str, serpapi_api_key: str | None, ...)`
- `run_chat_with_documents_ui(openai_api_key: str, uploaded_files: list, ...)`
- `run_deep_research_agent_ui(openai_api_key: str, serpapi_api_key: str, depth: int, ...)`

Within each file:

- Move the **top-level Streamlit logic** into the `run_*_ui` function:
  - Chat message rendering.
  - Input handling (`st.chat_input`).
  - Per-agent session state initialization.
- Leave these mostly unchanged:
  - LLM construction (`ChatOpenAI`, `OpenAI`).
  - Tools (`DuckDuckGoSearchRun` → SerpAPI for `search_and_chat` only).
  - Memory and message history wiring.
  - Chains / agents (`ConversationalRetrievalChain`, `AgentExecutor`, etc.).

At the bottom of each file, preserve standalone usage:

```python
if __name__ == "__main__":
    # For standalone runs, get keys locally using ui_common or direct st.text_input
    openai_api_key = ui_common.get_openai_api_key()
    run_basic_streaming_ui(openai_api_key=openai_api_key)
```

This keeps the **public behavior** of each original script intact while also making it callable from `multi_agent_app.py`.

---

## 5. Agent-by-Agent Migration Plan

### 5.1 `basic_streaming.py`

**Current:**

- Sidebar OpenAI key input.
- `st.session_state["messages"]` contains a list of `ChatMessage` instances.
- Custom `StreamHandler` streams tokens into a container.

**Planned changes:**

- Introduce `run_basic_streaming_ui(openai_api_key: str)`.
- Remove direct sidebar key input in this module; accept `openai_api_key` as a parameter (the unified app will provide it using `ui_common.get_openai_api_key()`).
- Optionally migrate message storage to a normalized format (e.g. list of dicts) but keep overall usage the same; or keep `ChatMessage` but ensure avatar mapping and rendering are consistent via `ui_common`.
- Reuse the existing `StreamHandler` without modification.

### 5.2 `basic_memory.py`

**Current:**

- Uses `StreamlitChatMessageHistory` and `RunnableWithMessageHistory`.
- Sets `st.set_page_config`, title, and explanatory markdown.
- Reads OpenAI API key from `st.secrets` or sidebar.

**Planned changes:**

- Introduce `run_basic_memory_ui(openai_api_key: str)`.
- Remove local logic for fetching the API key; let the unified app or wrapper handle that.
- Keep:
  - `StreamlitChatMessageHistory` and its key (`"langchain_messages"`).
  - The prompt template and chain (`RunnableWithMessageHistory`).
- Tweak only layout-related pieces:
  - Move page config to the unified app.
  - Make the explanatory text render within a standardized info panel or expander.

### 5.3 `minimal_agent.py`

**Current:**

- Uses `OpenAI(temperature=0, streaming=True)` and `load_tools(["ddg-search"])`.
- Initializes an agent via `initialize_agent` and uses `StreamlitCallbackHandler` for intermediate steps.
- Minimal UI; no explicit page config.

**Planned changes:**

- Introduce `run_minimal_agent_ui(openai_api_key: str)`.
- Explicitly pass `openai_api_key` into the `OpenAI` constructor rather than relying on environment variables.
- Keep `load_tools(["ddg-search"])` for now (no requirement to move this to SerpAPI in this app).
- Use standard chat history initialization and rendering via `ui_common`:
  - Unique session key, e.g. `"minimal_agent_messages"`.
- Render intermediate steps in the same style as `search_and_chat` if desired (using `StreamlitCallbackHandler` into a designated container).

### 5.4 `search_and_chat.py` (plus SerpAPI migration)

**Current:**

- Uses `StreamlitChatMessageHistory` + `ConversationBufferMemory`.
- `DuckDuckGoSearchRun` as the search tool.
- Renders agent intermediate steps with `st.status` blocks and stores them in `st.session_state["steps"]`.
- Handles page config and sidebar key input locally.

**Planned UI changes:**

- Introduce:

  ```python
  def run_search_and_chat_ui(
      openai_api_key: str,
      serpapi_api_key: str | None,
      show_steps: bool = True,
  ) -> None:
      ...
  ```

- Remove local OpenAI key input; rely on unified app to pass keys in.
- Keep:
  - `StreamlitChatMessageHistory`.
  - `ConversationBufferMemory`.
  - `ConversationalChatAgent` and `AgentExecutor`.
- Standardize intermediate steps rendering via `ui_common` while preserving the `st.session_state["steps"]` mechanism.

**Planned SerpAPI migration (logic):**

- Update dependencies in `pyproject.toml` to include SerpAPI support.
- Replace DuckDuckGo with SerpAPI:
  - Import: `SerpAPIWrapper` (or appropriate LangChain tool) from `langchain_community.utilities` or tools module, depending on versions.
  - Construct the search tool with `serpapi_api_key`.
  - Keep the interface to `ConversationalChatAgent` the same (name: `"Search"`, description, etc.).
- Wiring:
  - Ensure the unified app either:
    - Requires SerpAPI key for this agent, or
    - Shows a clear error if SerpAPI key is missing.

### 5.5 `chat_with_documents.py`

**Current:**

- Accepts sidebar PDF uploads.
- Builds a retriever via `configure_retriever(uploaded_files)` (cached resource).
- Uses `StreamlitChatMessageHistory`, `ConversationBufferMemory`, and `ConversationalRetrievalChain`.
- Uses custom callbacks (`StreamHandler`, `PrintRetrievalHandler`).

**Planned changes:**

- Introduce:

  ```python
  def run_chat_with_documents_ui(
      openai_api_key: str,
      uploaded_files: list,
  ) -> None:
      ...
  ```

- Move OpenAI API key acquisition out; accept as parameter.
- Keep:
  - `configure_retriever` and `@st.cache_resource` semantics.
  - Retrieval and QA logic untouched.
- Integrate PDF uploader as part of the unified app’s sidebar section for this agent:
  - The unified app passes `uploaded_files` into `run_chat_with_documents_ui`.
- Standardize:
  - Initial assistant message (“How can I help you?”).
  - Chat avatars and layout via `ui_common`.
  - Retrieval display style via `ui_common` (sharing patterns with other agents that show context).

### 5.6 Deep Research Agent (New)

**Goal:**

- Provide a “deep research” experience:
  - Multi-step reasoning and research over the web.
  - Use search tools (SerpAPI).
  - Plan → search → read → synthesize loops with clear visibility into steps.

**Design inspiration:**

- Patterns from LangGraph-based deep agents and UIs such as [`langchain-ai/deep-agents-ui`](https://github.com/langchain-ai/deep-agents-ui), which:
  - Communicate with a deployed graph via API.
  - Surface intermediate artifacts (files, steps) in the UI.

**Proposed logic:**

- New module: `streamlit_agent/deep_research_agent.py`.
- Components:
  - LLM: `ChatOpenAI` or `OpenAI` with streaming.
  - Tools:
    - SerpAPI search tool (`Search`).
    - Optionally a summarization/reading tool for URLs, or a simple chain that reads and summarizes content fetched via search results.
  - Memory:
    - Either `StreamlitChatMessageHistory` + `ConversationBufferMemory`, or a lighter pattern if we treat each deep research task as a single shot.

**UI:**

- `run_deep_research_agent_ui(openai_api_key: str, serpapi_api_key: str, depth: int, show_steps: bool)`.
- User provides:
  - Research query.
  - Depth (e.g., 1–3 or 1–5).
- UI shows:
  - Step-by-step status:
    - Search queries being executed.
    - Sources being read.
    - Intermediate notes/summaries.
  - Final synthesized answer in the main assistant message.
  - Optional “Sources & Notes” section listing URLs and main takeaways.

The initial implementation can be conservative (one or two search iterations, simple summarization) to keep it as a v1 MVP, while the UI structure allows for future extensions (LangGraph integration, debugging mode similar to `deep-agents-ui`).

---

## 6. Unified App Wiring & Rollout Plan

### Phase 1 – Shared UI Utilities

1. Add `streamlit_agent/ui_common.py`:
   - Implement:
     - `get_openai_api_key()`.
     - `get_serpapi_api_key()`.
     - Chat history initialization + rendering helpers.
     - Intermediate steps and retrieval context rendering helpers.
2. Refactor `basic_streaming.py` to use `ui_common` for:
   - API key acquisition (for standalone runs).
   - Standard chat rendering.
3. Verify behavior unchanged for standalone `basic_streaming.py`.

### Phase 2 – Per-Agent UI Functions

For each of the five existing target agents:

1. Introduce `run_*_ui` functions as described.
2. Move top-level `st.chat_message` / `st.chat_input` / `st.session_state` logic into those functions.
3. Replace local key inputs with function parameters.
4. Keep chain/agent construction logic intact.
5. Maintain `if __name__ == "__main__":` entrypoints using `ui_common` for keys.

Agents in this phase:

- `basic_streaming.py`
- `basic_memory.py`
- `minimal_agent.py`
- `search_and_chat.py`
- `chat_with_documents.py`

### Phase 3 – Implement `multi_agent_app.py`

1. Create `streamlit_agent/multi_agent_app.py`:
   - Set page config once.
   - Build sidebar:
     - Agent selector.
     - Global key inputs (OpenAI, SerpAPI).
     - Conditional per-agent options (uploaders, toggles, depth sliders, etc.).
2. In main area:
   - Render shared header UI (agent name, description).
   - Dispatch to the selected `run_*_ui` function, passing:
     - `openai_api_key` and `serpapi_api_key`.
     - Any additional options (e.g., `show_steps`, `depth`, `uploaded_files`).
3. Ensure session keys are namespaced per agent to avoid clashes.

### Phase 4 – SerpAPI Migration for `search_and_chat.py`

1. Update `pyproject.toml` to include SerpAPI dependencies required by LangChain:
   - E.g., `google-search-results` or the current recommended package.
2. Modify `search_and_chat.py`:
   - Replace imports of `DuckDuckGoSearchRun` with SerpAPI-based tool imports.
   - Instantiate the SerpAPI tool with the provided `serpapi_api_key`.
   - Keep the rest of the agent logic intact.
3. Update the unified app:
   - Require SerpAPI key for `search_and_chat` (or clearly warn and disable).
4. Test end-to-end:
   - Ensure chat history, memory, and intermediate steps still behave as before.

### Phase 5 – Implement Deep Research Agent

1. Create `streamlit_agent/deep_research_agent.py`:
   - Implement a v1 MVP deep research agent with:
     - LLM + SerpAPI-based search.
     - A loop or chain that:
       - Plans search queries.
       - Fetches and summarizes results.
       - Synthesizes an answer.
2. Implement `run_deep_research_agent_ui(...)`:
   - Use `ui_common` for chat layout and intermediate step visualization.
   - Provide sidebar controls for depth, optional debug mode toggles (similar in spirit to [`deep-agents-ui`](https://github.com/langchain-ai/deep-agents-ui) but simplified).
3. Wire into `multi_agent_app.py` as a selectable agent.

### Phase 6 – UX Polish and Documentation

1. Align visual details:
   - Consistent titles, icons, and messaging for “missing API key”, “upload docs”, “reset history”.
   - Ensure consistent avatars and chat spacing across agents.
2. Update `README.md`:
   - Document the new unified app:
     - `streamlit run streamlit_agent/multi_agent_app.py`
   - Explain that original scripts can still be run individually.
   - Document SerpAPI requirements and environment variables for keys.
   - Mention the new deep research agent and its capabilities.

---

## 7. How This Respects Minimal Logic Changes

- **Chains, memories, and tools remain in their current modules.**
  - We only adjust how they are called and how inputs/outputs are presented in the UI.
- **Prompting and agent types remain the same.**
  - No new prompt templates or agent types are introduced unless needed for the deep research MVP.
- **Behavioral fidelity is preserved.**
  - Each existing agent should behave identically (or near-identically) in both standalone and unified modes.
- **SerpAPI migration is localized.**
  - Only `search_and_chat.py` changes search providers, as explicitly requested.

This plan yields a **cohesive multi-agent Streamlit experience** that:

- Provides a modern, unified UI.
- Adds a new deep research capability aligned with current LangChain deep agent patterns (similar in spirit to [`deep-agents-ui`](https://github.com/langchain-ai/deep-agents-ui)).
- Keeps core agent logic stable and easy to reason about.



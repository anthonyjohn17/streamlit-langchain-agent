# Streamlit × LangChain agent lab

Portfolio project: interactive **Streamlit** apps that demonstrate **LangChain** agents—plus a unified hub to run every example from one place with **OpenAI** or **Google Gemini**.

** Maintainer:** [John Anthony](https://github.com/anthonyjohn17)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/anthonyjohn17/streamlit-langchain-agent?quickstart=1)

## What this repo shows

- **Multi-provider LLMs** — toggle between OpenAI and Gemini in the unified app where supported.
- **Agent patterns** — streaming chat, conversation memory, ReAct-style tools, SerpAPI search, RAG over PDFs, and a multi-step “deep research” flow.
- **Streamlit integrations** — LangChain callbacks and `StreamlitChatMessageHistory` wired into real UIs you can extend.

### Unified hub (recommended)

```bash
streamlit run unified_agent/multi_agent_app.py
```

The hub exposes:

| Agent | What it does |
|--------|----------------|
| **Basic Streaming Chat** | Token streaming from the chat model. |
| **Basic Memory Chat** | Session memory via `StreamlitChatMessageHistory`. |
| **Minimal ReAct Agent** | Small agent with web search tools (OpenAI in this build). |
| **Search & Chat (SerpAPI)** | Conversational agent with search, memory, and tool traces. |
| **Chat with Documents** | RAG-style Q&A over uploaded PDFs. |
| **Deep Research Agent** | Planning + web search + synthesis (SerpAPI; depth controlled in the sidebar). |

### Standalone examples (`streamlit_agent/`)

Each file is a self-contained demo you can run with `streamlit run streamlit_agent/<script>.py`:

- `basic_streaming.py` — streaming with chat models  
- `basic_memory.py` — memory with `StreamlitChatMessageHistory`  
- `mrkl_demo.py` — MRKL-style agent (LangChain MRKL docs pattern)  
- `minimal_agent.py` — minimal search-capable agent (`OPENAI_API_KEY` required)  
- `search_and_chat.py` — search + chat history  
- `simple_feedback.py` — chat with [streamlit-feedback](https://github.com/trubrics/streamlit-feedback) and optional [LangSmith](https://docs.smith.langchain.com/) tracing  
- `chat_with_documents.py` — document QA  
- `chat_with_sql_db.py` — natural language over a SQL database  
- `chat_pandas_df.py` — questions about a pandas `DataFrame` (**uses `PythonAstREPLTool`**, which can execute arbitrary code — see [langchain#7700](https://github.com/langchain-ai/langchain/issues/7700))  

Design notes and roadmap for the unified UI live in [`docs/UNIFIED_UI_PLAN.md`](docs/UNIFIED_UI_PLAN.md).

## Requirements

- **Python** 3.10–3.12 (see `pyproject.toml`; Docker uses 3.11)  
- **Poetry** for dependencies  

## Setup

```bash
poetry install
poetry shell
pre-commit install
```

## API keys

Configure keys via **environment variables** or **Streamlit secrets** (`/.streamlit/secrets.toml`). The unified app can also accept keys in the sidebar for local use.

| Key | Used for |
|-----|-----------|
| `OPENAI_API_KEY` | OpenAI chat models |
| `GEMINI_API_KEY` | Google Gemini |
| `SERPAPI_API_KEY` | Search & Chat and Deep Research agents |

Optional: LangSmith and other provider-specific settings as required by individual scripts.

## Docker

Build a small runtime image (BuildKit recommended):

```bash
DOCKER_BUILDKIT=1 docker build --target=runtime -t streamlit-langchain-hub:latest .
```

Run the unified hub (listens on all interfaces on port **8051** inside the container):

```bash
docker run --rm -p 8051:8051 \
  -e OPENAI_API_KEY=your_key \
  streamlit-langchain-hub:latest
```

Or use Compose from the repo root (after adjusting env vars as needed):

```bash
docker compose up --build
```

> **Note:** [`docker-compose.yml`](docker-compose.yml) mounts local `streamlit_agent/` and `unified_agent/` for quick iteration; for a production-style run, rely on the image contents only.

## Local development

Formatting and hooks:

```bash
poetry run black .
poetry run pre-commit run --all-files
```

## Contributing & security

This is a personal portfolio fork. Collaboration guidelines are in [`CONTRIBUTING.md`](CONTRIBUTING.md). For responsible disclosure, see [`SECURITY.md`](SECURITY.md).

## License

[Apache License 2.0](LICENSE).

## Attribution

This project builds on concepts and examples from the LangChain community, including the upstream **[langchain-ai/streamlit-agent](https://github.com/langchain-ai/streamlit-agent)** reference apps. Enhancements here (unified hub, Gemini support, deep research demo, Docker/devcontainer tweaks, and documentation) are maintained by [John Anthony](https://github.com/anthonyjohn17).

## More LangChain × Streamlit inspiration

Community demos worth browsing:

- [Web Explorer](https://web-explorer.streamlit.app/) — [source](https://github.com/langchain-ai/web-explorer)  
- [LangChain Teacher](https://lang-teacher.streamlit.app/) — [source](https://github.com/langchain-ai/langchain-teacher)  
- [Text Splitter Playground](https://langchain-text-splitter.streamlit.app/) — [source](https://github.com/langchain-ai/text-split-explorer)

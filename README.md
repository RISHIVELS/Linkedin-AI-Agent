# LinkedIn Agent

## Overview

LinkedIn Agent is a modular Python application that turns a single topic into:

- a researched LinkedIn post
- a refined final draft
- a matching generated image

The project now has two layers:

- `linkedin_agent.ipynb` for the original notebook-based workflow
- a modular app implementation with a Gradio chat interface for everyday use

The UI is intentionally simple and chat-like. A user enters a topic, the agent researches it, writes LinkedIn content, improves the draft if needed, and shows the final post alongside the generated image.

## What the Project Does

When a user enters a topic, the app:

1. Researches the topic using MCP-connected search and scraping tools.
2. Extracts five concise research insights.
3. Writes a LinkedIn post in a professional, readable format.
4. Evaluates the draft for quality and relevance.
5. Revises the post if the evaluator decides it needs improvement.
6. Generates a matching image prompt.
7. Creates an image based on that prompt.

## How It Works

The content pipeline is built with LangGraph and organized as a state-driven workflow.

### Workflow

`topic -> research -> draft -> evaluate -> optional feedback loop -> image prompt -> image generation`

### Main Components

- `config.py`
  Loads environment variables, resolves local MCP commands, and prepares observability settings.

- `schemas.py`
  Defines the workflow state and structured output models used by the LLM.

- `workflow.py`
  Contains the end-to-end LinkedIn agent pipeline, including research, drafting, evaluation, revision, and image generation.

- `app.py`
  Builds the Gradio UI with a simple modern chat layout and image output panel.

- `main.py`
  Launches the Gradio application.

## Project Structure

```text
LinkedinAgent/
├── .env
├── .gitignore
├── .python-version
├── .venv/
├── README.md
├── linkedin_agent.ipynb
├── linkedin_agent/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── schemas.py
│   └── workflow.py
├── main.py
├── pyproject.toml
└── uv.lock
```

## Tech Stack

- Python 3.13+
- Gradio
- LangChain
- LangGraph
- LangChain MCP Adapters
- OpenAI via `langchain-openai`
- Hugging Face Hub inference
- Serper MCP server
- Scrapling MCP server
- Pillow

## Requirements

Before running the app, make sure you have:

- Python 3.13 or later
- `uv` installed
- valid API keys for the required providers
- the project dependencies installed in the local environment

## Environment Variables

Create a `.env` file in the project root with these values:

```env
OPENAI_API_KEY=
SERPER_API_KEY=
GROQ_API_KEY=
LANGSMITH_TRACING=
LANGSMITH_ENDPOINT=
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=
HF_TOKEN=
```

### Variable Notes

- `OPENAI_API_KEY` is required for content generation and evaluation.
- `SERPER_API_KEY` is required for research search tools.
- `HF_TOKEN` is required for image generation.
- `LANGSMITH_*` variables are optional but useful for tracing and debugging.
- `GROQ_API_KEY` can remain in the environment if you want to keep parity with the original notebook setup.

Do not commit real secret values to version control.

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd LinkedinAgent
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Add your environment variables

Create the `.env` file in the project root and add the required keys.

## How to Run

### Run the Gradio App

```bash
uv run python main.py
```

This starts a simple chat-style interface where:

- the user enters a topic
- the assistant returns the LinkedIn post in the chat area
- the generated image appears in the image panel

### Run the Original Notebook

If you want to use the notebook version:

1. Open `linkedin_agent.ipynb`.
2. Select the project virtual environment as the kernel.
3. Run the cells in order.

## UI Behavior

The Gradio interface is designed as a minimal GPT-style experience:

- one topic input box
- one conversation area
- one image output area
- a clear button to reset the session

The UI keeps the interaction lightweight while still showing both generated assets clearly.

## Notes About the Refactor

The original notebook logic has been migrated into reusable Python modules. During the refactor, the following improvements were also added:

- the workflow is reusable outside the notebook
- the feedback loop is bounded to avoid endless revision cycles
- environment handling is centralized
- the Gradio app launches from `main.py`

## Known Limitations

- The app depends on external APIs and will not work without valid credentials.
- MCP command availability can vary depending on the local environment.
- In restricted sandbox environments, opening a local Gradio server may fail because no local ports are available.

## Summary

This project is now a modular LinkedIn content generation app with a clean Gradio front end. The notebook remains available as the original development version, while the new Python package provides a structured workflow that is easier to maintain, extend, and run.

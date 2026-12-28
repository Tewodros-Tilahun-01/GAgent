---
title: GALA AGENT
emoji: 👁
colorFrom: red
colorTo: blue
sdk: static
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# GAgent

GAgent is a Gradio research chat app powered by LangGraph and Google Gemini. It can search and fetch web pages, look up Wikipedia and arXiv, calculate, and read downloaded files including PDFs and spreadsheets. Tool activity can be shown in the chat settings.

## Setup

Requires Python 3.10 or newer. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` to a Google AI Studio API key, then start the app:

```bash
python chat.py
```

Open the local URL printed by Gradio in your browser.

## Configuration

| Variable         | Required | Default | Purpose                           |
| ---------------- | -------- | ------- | --------------------------------- |
| `GOOGLE_API_KEY` | Yes      | —       | Authenticates requests to Gemini. |

The Python attachment runner needs Docker installed and available on `PATH`. The chat app itself can run without Docker; only that tool will be unavailable.

## Project files

- `chat.py` — Gradio chat interface.
- `agent.py` — Gemini and LangGraph agent setup.
- `tools/` — web, file, calculation, and Python execution tools.
- `app.py` — scoring API submission helper.

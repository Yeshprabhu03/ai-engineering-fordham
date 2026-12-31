# Fordham University AI Assistant (RamBot)

This directory contains RamBot, a chatbot that answers questions about Fordham University from the university's own web pages. It is a student project, not an official Fordham service.

## 🚀 Live Demo

**[Click here to view and interact with the deployed Streamlit application!](https://ai-engineering-fordham-chatbot.streamlit.app/)**


---

## Technical Overview

*   **Data:** About 9,500 pages scraped from Fordham's website, split into about 45,000 unique passages and embedded with OpenAI's `text-embedding-3-small`. A separate set of 2026-27 admissions documents covers current Gabelli graduate prices and deadlines.
*   **Agent:** `gpt-4o-mini` chooses from six read-only tools: search, program cost, school tuition, program comparison, deadlines and office contacts. Gabelli program totals and deadline status are worked out in code, not by the model.
*   **Search:** Hybrid search, 70% vector similarity and 30% keywords (BM25), so exact terms such as course codes are found. A search takes about 0.4 seconds, most of it the embedding request.
*   **Answer checks:** Dollar amounts, dates, GPAs, links, email addresses and phone numbers that no lookup returned are removed. A price must also match its program and academic year.
*   **Usage limits:** 20 questions a day per visitor session and 200 a day in total.
*   **Offline preparation:** Chunking and embedding run ahead of time. The app downloads the finished files from a Hugging Face dataset on first start.

## Run it

Set `OPENAI_API_KEY` in a `.env` file, then run these from the main repository folder:

```bash
pip install -r fordham_chatbot/requirements.txt
streamlit run fordham_chatbot/fordham_rag_app.py
```

Run the checks from this folder. They need `pytest` but no API key. The search checks use the downloaded data, so start the app once first:

```bash
python -m pytest
```

For the engineering challenges behind it, see **[PORTFOLIO.md](PORTFOLIO.md)**.

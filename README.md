# 🎬 Movie Recommender Chatbot

An interactive **Retrieval-Augmented Generation (RAG)** chatbot that recommends
movies from the **TMDB 5000 Movie Dataset** based on natural-language queries.
Built for the AI Technologies course homework.

Ask things like *“Suggest a sci-fi movie similar to Interstellar”* or *“good
comedies from the 2000s”*; the bot retrieves semantically similar movies and a
local LLM explains its recommendations. It remembers the conversation, so
follow-ups like *“suggest a darker one”* work.

## 🎥 Demo video

[![Watch the demo on YouTube](https://img.youtube.com/vi/lrdHgbIkIsY/hqdefault.jpg)](https://www.youtube.com/watch?v=lrdHgbIkIsY)

**Watch the demo:** <https://www.youtube.com/watch?v=lrdHgbIkIsY>

The video shows three conversation flows: similarity-based, multi-turn genre with follow-ups (demonstrating conversational memory), and mood-based queries.

Author: **Czifra Barnabás** — Neptun: **NX9GA4**

## Technologies

| # | Technology | Role |
|---|------------|------|
| 1 | **Sentence Transformers** (`all-MiniLM-L6-v2`) | 384-dim embeddings of movie overviews and queries |
| 2 | **FAISS** | Vector store for fast k-NN semantic retrieval |
| 3 | **Ollama** + `llama3.2:3b` | Local LLM that generates recommendations |
| 4 | **LangChain** | RAG orchestration: splitter, retrieval chain, conversational memory |
| 5 | **Streamlit** | Web chat interface |
| 6 | **Pandas** | TMDB CSV loading & preprocessing |

## Architecture

```
User Query → Streamlit UI → LangChain RAG Chain
             → [Sentence Transformer → FAISS Retrieval → Ollama LLM]
             → Response + Source Movies → Streamlit UI
```

## Project layout

```
app.py                     # Streamlit chat UI
src/
  config.py                # model names, paths, top-k, chunk params
  data_loader.py           # TMDB CSV → cleaned Documents (Pandas)
  vector_index.py          # embeddings + FAISS build/persist/load
  rag_chain.py             # history-aware RAG chain + memory
scripts/download_dataset.py  # fetch tmdb_5000_movies.csv into data/
tests/                     # pytest suite (data, index, end-to-end RAG)
```

## Setup

1. **Install dependencies** (already present in `.venv`):
   ```bash
   pip install -r requirements.txt
   ```
2. **Get the dataset** — place `tmdb_5000_movies.csv` in `data/`:
   ```bash
   python scripts/download_dataset.py
   ```
   (or download manually from
   [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata))
3. **Start Ollama and pull the model**:
   ```bash
   ollama serve &
   ollama pull llama3.2:3b
   ```

## Run

```bash
streamlit run app.py
```

The first launch embeds ~4800 movies and persists the FAISS index to
`faiss_index/`; subsequent launches load it in seconds.

## Test

```bash
pytest                       # all tests
pytest tests/test_rag_chain.py   # end-to-end (auto-skips if Ollama is down)
```

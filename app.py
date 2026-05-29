"""Streamlit chat UI for the Movie Recommender Chatbot.

User Query -> Streamlit -> LangChain RAG chain
             [Sentence Transformer -> FAISS -> Ollama LLM] -> Response + Sources
"""

import uuid

import streamlit as st

from src import config
from src.rag_chain import ask, build_conversational_chain, check_llm_available

st.set_page_config(page_title="🎬 Movie Recommender Chatbot", page_icon="🎬", layout="wide")

st.title("🎬 Movie Recommender Chatbot")
st.caption(
    "Ask for movies in plain language — e.g. *“Suggest a sci-fi movie similar to "
    "Interstellar”* or *“good comedies from the 2000s”*. Powered by RAG over the "
    "TMDB 5000 dataset (sentence-transformers + FAISS + Ollama llama3.2:3b + LangChain)."
)


@st.cache_resource(show_spinner="Loading movie index and RAG chain (first run embeds ~5000 movies)…")
def get_chain():
    return build_conversational_chain()


# Stable per-session id so the chain's memory tracks this conversation.
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Preflight: Ollama + model must be available.
ok, msg = check_llm_available()
if not ok:
    st.error(f"⚠️ {msg}")
    st.stop()

try:
    chain = get_chain()
except FileNotFoundError as exc:
    st.error(f"⚠️ {exc}")
    st.stop()


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 {len(sources)} source movies"):
        for i, doc in enumerate(sources, 1):
            md = doc.metadata
            rating = md.get("rating")
            rating_str = f"⭐ {rating:.1f}" if rating is not None else "⭐ n/a"
            st.markdown(
                f"**{i}. {md.get('title', 'Unknown')}** — {rating_str}  \n"
                f"_{md.get('genres', '')}_  \n"
                f"[More info]({md.get('link', '')})"
            )
            st.caption(md.get("overview", ""))
            st.divider()


# Replay history.
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m["role"] == "assistant":
            render_sources(m.get("sources", []))

# Chat input.
if prompt := st.chat_input("What kind of movie are you in the mood for?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Finding movies…"):
            result = ask(chain, prompt, session_id=st.session_state.session_id)
        st.write(result["answer"])
        render_sources(result["sources"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        f"- **Embeddings:** {config.EMBEDDING_MODEL}\n"
        f"- **Vector store:** FAISS (top-{config.TOP_K})\n"
        f"- **LLM:** Ollama `{config.LLM_MODEL}`\n"
        "- **Orchestration:** LangChain RAG + memory\n"
        "- **Data:** TMDB 5000 Movie Dataset"
    )
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

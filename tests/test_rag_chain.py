"""End-to-end RAG chain tests. Skipped automatically if Ollama is unavailable."""

import pytest
from langchain_core.documents import Document

from src import rag_chain, vector_index

_ok, _msg = rag_chain.check_llm_available()
requires_ollama = pytest.mark.skipif(not _ok, reason=f"Ollama unavailable: {_msg}")


@pytest.fixture(scope="module")
def chain():
    docs = [
        Document(page_content="Interstellar. Astronauts travel through a wormhole to save humanity.",
                 metadata={"title": "Interstellar", "genres": "Science Fiction", "rating": 8.6,
                           "link": "x", "overview": "space"}),
        Document(page_content="The Martian. An astronaut is stranded alone on Mars and must survive.",
                 metadata={"title": "The Martian", "genres": "Science Fiction", "rating": 8.0,
                           "link": "x", "overview": "mars"}),
        Document(page_content="Superbad. Two friends try to have one last wild night before college.",
                 metadata={"title": "Superbad", "genres": "Comedy", "rating": 7.6,
                           "link": "x", "overview": "comedy"}),
    ]
    vs = vector_index.build_index(docs, save=False)
    return rag_chain.build_conversational_chain(vectorstore=vs)


@requires_ollama
def test_similarity_query_returns_answer_and_sources(chain):
    res = rag_chain.ask(chain, "a sci-fi movie about space travel", session_id="t1")
    assert isinstance(res["answer"], str) and res["answer"].strip()
    assert len(res["sources"]) > 0
    assert any(s.metadata["genres"] == "Science Fiction" for s in res["sources"])


@requires_ollama
def test_conversational_memory_followup(chain):
    rag_chain.ask(chain, "Recommend a space movie", session_id="mem")
    res = rag_chain.ask(chain, "Is it suitable for fans of survival stories?", session_id="mem")
    # Follow-up resolves without re-stating the subject; chain stays grounded.
    assert isinstance(res["answer"], str) and res["answer"].strip()
    history = rag_chain.get_session_history("mem")
    assert len(history.messages) >= 4  # 2 user + 2 assistant turns


@requires_ollama
def test_sessions_are_isolated(chain):
    rag_chain.ask(chain, "Recommend a comedy", session_id="A")
    hist_b = rag_chain.get_session_history("B")
    assert len(hist_b.messages) == 0

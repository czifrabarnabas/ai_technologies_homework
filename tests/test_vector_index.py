"""Index build + retrieval tests (uses the real embedding model on a tiny set)."""

from langchain_core.documents import Document

from src import vector_index


def _docs():
    return [
        Document(page_content="Interstellar. A team travels through a wormhole in space.",
                 metadata={"title": "Interstellar", "genres": "Science Fiction"}),
        Document(page_content="The Hangover. Friends lose the groom during a wild bachelor party.",
                 metadata={"title": "The Hangover", "genres": "Comedy"}),
        Document(page_content="Toy Story. Toys come to life when humans are away.",
                 metadata={"title": "Toy Story", "genres": "Animation"}),
    ]


def test_split_documents_preserves_metadata():
    chunks = vector_index.split_documents(_docs())
    assert len(chunks) >= 3
    assert all("title" in c.metadata for c in chunks)


def test_build_and_retrieve_topk():
    vs = vector_index.build_index(_docs(), save=False)
    retriever = vs.as_retriever(search_kwargs={"k": 2})
    results = retriever.invoke("a movie set in outer space")
    assert len(results) == 2
    # The space movie should be the top semantic match.
    assert results[0].metadata["title"] == "Interstellar"


def test_embedding_dimension():
    emb = vector_index.get_embeddings()
    vec = emb.embed_query("hello world")
    assert len(vec) == 384  # all-MiniLM-L6-v2

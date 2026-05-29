"""Embedding + FAISS vector index (sentence-transformers all-MiniLM-L6-v2).

Documents are split with ``RecursiveCharacterTextSplitter``, embedded with the
HuggingFace ``all-MiniLM-L6-v2`` model, and indexed in a FAISS store that is
persisted to disk so the (slow) embedding step runs only once.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazily construct the shared embedding model (all-MiniLM-L6-v2)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents with RecursiveCharacterTextSplitter (per spec)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def build_index(documents: List[Document], save: bool = True) -> FAISS:
    """Build a FAISS vector store from movie documents."""
    chunks = split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    if save:
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(config.INDEX_DIR))
    return vectorstore


def load_index(index_dir: Path | str | None = None) -> FAISS:
    """Load a previously persisted FAISS index from disk."""
    path = Path(index_dir) if index_dir is not None else config.INDEX_DIR
    return FAISS.load_local(
        str(path),
        get_embeddings(),
        allow_dangerous_deserialization=True,  # self-generated, local index
    )


def get_vectorstore(documents: List[Document] | None = None) -> FAISS:
    """Load the persisted index if present, otherwise build and persist it.

    ``documents`` is required only when the index must be built.
    """
    if config.INDEX_DIR.exists() and any(config.INDEX_DIR.iterdir()):
        return load_index()
    if documents is None:
        from .data_loader import load_documents

        documents = load_documents()
    return build_index(documents)

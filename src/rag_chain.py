"""RAG chain: history-aware retrieval + local LLM generation + memory.

Mirrors the course LangChain conventions:
``create_history_aware_retriever`` reformulates follow-ups, ``create_retrieval_chain``
combines retrieval with a ``create_stuff_documents_chain`` generation step, and
``RunnableWithMessageHistory`` provides per-session conversational memory.
"""

from __future__ import annotations

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

from . import config
from .vector_index import get_vectorstore

# In-memory conversation store keyed by session id.
_session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()
    return _session_store[session_id]


CONTEXTUALIZE_PROMPT = (
    "Given a chat history and the latest user question which might reference "
    "context in the chat history, formulate a standalone question which can be "
    "understood without the chat history. Do NOT answer the question, just "
    "reformulate it if needed and otherwise return it as is."
)

ANSWER_PROMPT = (
    "You are a friendly movie recommendation assistant. Use ONLY the movies in "
    "the retrieved context below to make recommendations. For each suggestion, "
    "name the movie title and briefly explain why it fits the user's request. "
    "If none of the retrieved movies fit, say so honestly. Do not invent movies "
    "that are not in the context.\n\n"
    "Retrieved movies:\n{context}"
)


def check_llm_available(model: str = config.LLM_MODEL) -> tuple[bool, str]:
    """Check the Ollama runtime and required model are reachable.

    Returns ``(ok, message)`` so callers can show an actionable error.
    """
    try:
        import ollama

        models = [m.model for m in ollama.list().models]
    except Exception as exc:  # ollama not running / not installed
        return False, (
            f"Could not reach the Ollama runtime ({exc}). "
            "Start it with `ollama serve`."
        )
    if not any(m == model or m.startswith(model.split(":")[0]) for m in models):
        return False, (
            f"Model '{model}' is not installed. Run `ollama pull {model}`."
        )
    return True, "ok"


def build_llm(model: str = config.LLM_MODEL) -> ChatOllama:
    return ChatOllama(model=model, temperature=0.3)


def build_conversational_chain(vectorstore=None) -> RunnableWithMessageHistory:
    """Assemble the full history-aware RAG chain with conversational memory."""
    if vectorstore is None:
        vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
    llm = build_llm()

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ANSWER_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    combine_docs_chain = create_stuff_documents_chain(llm, answer_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, combine_docs_chain)

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )


def ask(chain: RunnableWithMessageHistory, question: str, session_id: str = "default") -> dict:
    """Invoke the chain and return ``{answer, sources}``."""
    result = chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    )
    return {"answer": result["answer"], "sources": result.get("context", [])}

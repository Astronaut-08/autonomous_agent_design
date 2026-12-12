"""Agentic RAG на ChromaDB: агент сам вирішує, коли шукати, оцінює релевантність і переписує запит."""
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from config import CHROMA_DIR, KB_DIR
from llm import get_embeddings, get_llm

_vs: Chroma | None = None


def get_vectorstore() -> Chroma:
    global _vs
    if _vs is not None:
        return _vs
    _vs = Chroma(collection_name="shopping_kb", embedding_function=get_embeddings(),
                 persist_directory=str(CHROMA_DIR))
    if _vs._collection.count() == 0:  # першa індексація
        docs = []
        for path in sorted(KB_DIR.glob("*.md")):
            docs.append(Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name}))
        chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=80).split_documents(docs)
        _vs.add_documents(chunks)
    return _vs


class Grade(BaseModel):
    relevant: bool = Field(description="Чи відповідають знайдені фрагменти питанню")
    better_query: str = Field(description="Якщо не відповідають: покращений пошуковий запит, інакше порожній рядок")


def agentic_retrieve(question: str, max_rounds: int = 2) -> list[Document]:
    """Retrieve -> grade -> (rewrite -> retrieve). Не більше max_rounds раундів."""
    vs = get_vectorstore()
    grader = get_llm().with_structured_output(Grade)
    query = question
    docs: list[Document] = []
    for _ in range(max_rounds):
        docs = vs.similarity_search(query, k=4)
        context = "\n---\n".join(d.page_content for d in docs)
        try:
            g = grader.invoke(f"Питання: {question}\n\nФрагменти:\n{context}\n\nОціни релевантність.")
        except Exception:  # noqa: BLE001
            break  # якщо модель не повернула структуру, беремо те, що знайшли
        if g.relevant or not g.better_query: # type: ignore
            break
        query = g.better_query # type: ignore
    return docs


class KBInput(BaseModel):
    question: str = Field(description="Питання щодо вибору товару: технології, бренди, гарантія, поради")


@tool(args_schema=KBInput)
def knowledge_base_search(question: str) -> str:
    """Пошук у базі знань (гід з вибору, ANC/кодеки, рейтинги виробників, поради, гарантія). НЕ для цін і наявності."""
    docs = agentic_retrieve(question)
    if not docs:
        return "Нічого не знайдено в базі знань."
    return "\n\n".join(f"[{d.metadata.get('source')}]\n{d.page_content}" for d in docs)

import os, dotenv
dotenv.load_dotenv()
import chromadb

from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_core.tools import tool

from schema import SearchKnowlegdeInput
 
# ── Створення бази знань ─────────────────────────────────────────
chroma_client = chromadb.Client()
knowledge_base = chroma_client.create_collection('domain_knowledge')
 
# Документи для вашої доменної області (≥8 штук)
# Згенеровані data про кафе 
DOCUMENTS = [
    "Графік роботи кафе: понеділок-п'ятниця з 8:00 до 22:00, субота та неділя з 10:00 до 23:00. "
    "Кухня приймає останні замовлення за 30 хвилин до закриття.",
    "Доставка працює в межах 5 км від кафе. Безкоштовна доставка від 600 грн, інакше коштує 80 грн. "
    "Середній час доставки 45 хвилин.",
    "Бронювання столика приймається щонайменше за 2 години. Для компаній від 6 осіб потрібен депозит "
    "500 грн, який зараховується в рахунок.",
    "Гостям із тяжкою алергією слід попередити офіціанта до замовлення.",
    "Програма лояльності: з кожного чека нараховується 5% бонусами. Бонусами можна оплатити до 30% "
    "наступного замовлення.",
    "Оплата приймається готівкою, банківською карткою, Apple Pay та Google Pay. "
    "Чайові можна додати під час оплати карткою.",
    "У кафе є дитяче меню за запитом, дитячі стільчики та куточок з розмальовками. "
    "Іменинникам у день народження дарують десерт.",
    "З домашніми тваринами можна відвідувати лише літню терасу. Wi-Fi безкоштовний, "
    "пароль вказаний на чеку.",
    "Бізнес-ланч діє в будні з 12:00 до 15:00 і дає знижку 15% на супи та салати.",
]

COLLECTION_NAME = "cafe_knowledge"
_collection = None
_embedding_function = None


def set_embedding_function(embedding_function) -> None:
    """Підмінити embedding-модель (потрібно для тестів без Ollama)."""
    global _embedding_function, _collection
    _embedding_function = embedding_function
    _collection = None


def get_collection():
    """Створює колекцію при першому зверненні й завантажує документи."""
    global _collection
    if _collection is None:
        embedding_function = _embedding_function or OllamaEmbeddingFunction(
            model_name=os.getenv("EMBED_MODEL", "bge-m3"),
            url=os.getenv("OLLAMA_HOST_URL", "http://localhost:11434"),
        )
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=embedding_function, # type: ignore
            configuration={"hnsw": {"space": "cosine"}},
        )
        collection.upsert(documents=DOCUMENTS, ids=[f"doc_{i}" for i in range(len(DOCUMENTS))])
        _collection = collection
    return _collection
 
# ── RAG Tool ─────────────────────────────────────────────────────
@tool(args_schema=SearchKnowlegdeInput)
def search_knowledge(query: str) -> str:
    """Пошук довідкової інформації про кафе у базі знань.

    Використовуйте для питань про правила та сервіс: графік роботи, доставку,
    бронювання, оплату, бонуси, скасування замовлення, загальну політику щодо
    алергенів, дітей і тварин, акції.
    НЕ використовуйте для пошуку страв, їх цін, наявності чи підрахунку суми.

    Повертає топ-3 релевантних документи.
    """
    found = get_collection().query(query_texts=[query], n_results=3)
    return "\n---\n".join(found["documents"][0]) # type: ignore

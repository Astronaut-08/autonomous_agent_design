"""Налаштування. Усе можна перевизначити змінними оточення."""
import os, dotenv
dotenv.load_dotenv()
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
KB_DIR = DATA_DIR / "kb"
CATALOG_PATH = DATA_DIR / "catalog.json"
CHROMA_DIR = BASE_DIR / "chroma_db"
CHECKPOINT_DB = BASE_DIR / "checkpoints.sqlite"


MODEL = os.getenv("OLLAMA_MODEL", "GPT_MODEL")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "GPT_EMBED_MODEL")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "GPT_BASE_URL")

# Захист від нескінченних циклів plan -> execute -> replan
MAX_STEPS = int(os.getenv("MAX_STEPS", "12"))
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "60"))

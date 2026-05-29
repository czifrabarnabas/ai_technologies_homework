"""Central configuration for the Movie Recommender Chatbot.

All technology choices named in the homework specification are surfaced here so
they are easy to find and verify.
"""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "tmdb_5000_movies.csv"
INDEX_DIR = PROJECT_ROOT / "faiss_index"

# --- Technologies (spec) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # sentence-transformers, 384-dim
LLM_MODEL = "llama3.2:3b"  # Ollama local LLM

# --- Pipeline parameters ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

# --- TMDB ---
TMDB_MOVIE_URL = "https://www.themoviedb.org/movie/{id}"

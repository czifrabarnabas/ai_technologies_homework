"""Data loading and preprocessing for the TMDB 5000 Movie Dataset (Pandas).

Turns the raw CSV into clean LangChain ``Document`` objects: the movie overview
is the page content (the text we embed), and title/genres/rating/link live in
metadata for retrieval signal and source attribution.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import List

import pandas as pd
from langchain_core.documents import Document

from . import config


def _parse_genres(raw) -> str:
    """Convert the genres field into a readable, comma-separated string.

    Handles the canonical TMDB format (a JSON-encoded list of ``{"id", "name"}``
    objects) as well as already-plain strings, so the loader is robust to the
    common dataset mirrors.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    # Canonical TMDB: JSON / Python-literal list of genre dicts.
    if text.startswith("["):
        try:
            items = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            try:
                items = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return ""
        names = [d.get("name", "") for d in items if isinstance(d, dict)]
        return ", ".join(n for n in names if n)
    # Some mirrors store genres as plain space- or comma-separated text.
    if "," in text:
        return ", ".join(p.strip() for p in text.split(",") if p.strip())
    return ", ".join(text.split())


def load_movies(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load and clean the TMDB dataset into a tidy DataFrame.

    Raises a clear, actionable error if the dataset file is missing.
    """
    path = Path(csv_path) if csv_path is not None else config.DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"TMDB dataset not found at '{path}'.\n"
            "Download the TMDB 5000 Movie Dataset and place "
            "'tmdb_5000_movies.csv' in the data/ directory.\n"
            "Kaggle: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata\n"
            "Or run: python scripts/download_dataset.py"
        )

    df = pd.read_csv(path)

    # Filter out rows with missing/empty overviews — they carry no semantics.
    df = df[df["overview"].notna()].copy()
    df["overview"] = df["overview"].astype(str).str.strip()
    df = df[df["overview"] != ""]

    df["genres_text"] = df["genres"].apply(_parse_genres)
    df["rating"] = df.get("vote_average", pd.Series(dtype=float))
    df["link"] = df["id"].apply(lambda i: config.TMDB_MOVIE_URL.format(id=int(i)))

    df = df.reset_index(drop=True)
    return df


def build_documents(df: pd.DataFrame) -> List[Document]:
    """Convert cleaned movie rows into LangChain ``Document`` objects."""
    documents: List[Document] = []
    for _, row in df.iterrows():
        title = str(row["title"])
        genres = row["genres_text"]
        rating = row["rating"]
        # Lightly prepend title/genres so embeddings carry that signal too.
        content = f"{title} ({genres}). {row['overview']}"
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "title": title,
                    "genres": genres,
                    "rating": float(rating) if pd.notna(rating) else None,
                    "link": row["link"],
                    "overview": row["overview"],
                },
            )
        )
    return documents


def load_documents(csv_path: Path | str | None = None) -> List[Document]:
    """Convenience: load + clean + convert in one call."""
    return build_documents(load_movies(csv_path))

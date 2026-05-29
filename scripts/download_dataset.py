"""Download the TMDB 5000 Movie Dataset CSV into data/.

The canonical dataset lives on Kaggle (auth required). This helper fetches a
public mirror that preserves the canonical column format (JSON-encoded genres).
If it fails, download manually from Kaggle and place the file at
``data/tmdb_5000_movies.csv``.
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "tmdb_5000_movies.csv"
MIRRORS = [
    "https://raw.githubusercontent.com/vamshi121/TMDB-5000-Movie-Dataset/main/tmdb_5000_movies.csv",
    "https://raw.githubusercontent.com/jjaabb/data-sets/master/tmdb_5000_movies.csv",
]


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Dataset already present: {DEST}")
        return 0
    for url in MIRRORS:
        try:
            print(f"Downloading from {url} …")
            urllib.request.urlretrieve(url, DEST)
            if DEST.stat().st_size > 1_000_000:
                print(f"Saved {DEST} ({DEST.stat().st_size} bytes)")
                return 0
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
    print(
        "Could not download automatically. Get the dataset from Kaggle:\n"
        "  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata\n"
        f"and place 'tmdb_5000_movies.csv' at {DEST}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())

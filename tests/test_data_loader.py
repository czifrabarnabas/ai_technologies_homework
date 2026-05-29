"""Unit tests for the TMDB data pipeline (no model/LLM required)."""

import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src import data_loader


def _write_csv(tmp_path: Path) -> Path:
    csv = tmp_path / "movies.csv"
    csv.write_text(
        textwrap.dedent(
            '''\
            id,title,overview,genres,vote_average
            1,Good Movie,A thrilling space adventure.,"[{""id"": 878, ""name"": ""Science Fiction""}, {""id"": 12, ""name"": ""Adventure""}]",7.5
            2,No Overview,,"[{""id"": 18, ""name"": ""Drama""}]",6.0
            3,Plain Genres,A cozy comedy.,"Comedy, Romance",6.8
            '''
        )
    )
    return csv


def test_genre_parsing_json():
    raw = '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    assert data_loader._parse_genres(raw) == "Action, Adventure"


def test_genre_parsing_plain_and_empty():
    assert data_loader._parse_genres("Comedy, Romance") == "Comedy, Romance"
    assert data_loader._parse_genres("") == ""
    assert data_loader._parse_genres(None) == ""


def test_missing_overview_filtered(tmp_path):
    df = data_loader.load_movies(_write_csv(tmp_path))
    titles = set(df["title"])
    assert "No Overview" not in titles  # filtered
    assert {"Good Movie", "Plain Genres"} <= titles


def test_link_and_rating(tmp_path):
    df = data_loader.load_movies(_write_csv(tmp_path))
    good = df[df["title"] == "Good Movie"].iloc[0]
    assert good["link"] == "https://www.themoviedb.org/movie/1"
    assert good["rating"] == 7.5
    assert good["genres_text"] == "Science Fiction, Adventure"


def test_build_documents(tmp_path):
    docs = data_loader.load_documents(_write_csv(tmp_path))
    assert len(docs) == 2  # missing-overview row dropped
    doc = next(d for d in docs if d.metadata["title"] == "Good Movie")
    assert "thrilling space adventure" in doc.page_content
    assert doc.metadata["genres"] == "Science Fiction, Adventure"
    assert doc.metadata["rating"] == 7.5
    assert doc.metadata["link"].endswith("/movie/1")


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        data_loader.load_movies("/nonexistent/path/movies.csv")

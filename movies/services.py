"""Semantic movie search.

1. On first use, embed every movie description once and keep the vectors in memory.
2. search(query): embed the query, compare it with every movie, return the top K.
3. similar_movies(title): compare that movie's vector with every other movie.
"""
import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from django.conf import settings

from .embeddings import OpenAIEmbedder

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...
    def embed_many(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Movie:
    title: str
    description: str
    embedding: list[float]


@dataclass(frozen=True)
class MovieMatch:
    title: str
    description: str
    similarity: float


class MovieNotFoundError(LookupError):
    pass


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How closely two vectors point the same way: 1 = same meaning, 0 = unrelated."""
    dot_product = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class MovieService:
    def __init__(self, embedder: Embedder, data_file: Path, top_k: int = 3) -> None:
        self.embedder = embedder
        self.data_file = Path(data_file)
        self.top_k = top_k
        self._movies: list[Movie] | None = None
        self._lock = threading.Lock()

    @property
    def movies(self) -> list[Movie]:
        """Movies with embeddings, built on the first request and then reused."""
        if self._movies is None:
            with self._lock:
                if self._movies is None:  # another thread may have loaded it meanwhile
                    self._movies = self._load_movies()
        return self._movies

    def _load_movies(self) -> list[Movie]:
        with self.data_file.open(encoding="utf-8") as f:
            data = json.load(f)

        descriptions = [item["description"] for item in data]
        embeddings = self.embedder.embed_many(descriptions)

        movies = [
            Movie(item["title"], item["description"], embedding)
            for item, embedding in zip(data, embeddings, strict=True)
        ]
        logger.info("%d movies loaded with embeddings.", len(movies))
        return movies

    def search(self, query: str) -> list[MovieMatch]:
        query_embedding = self.embedder.embed(query)
        return self._rank(query_embedding, self.movies)

    def similar_movies(self, title: str) -> list[MovieMatch]:
        selected = self.find_movie(title)
        others = [m for m in self.movies if m.title.lower() != selected.title.lower()]
        return self._rank(selected.embedding, others)

    def find_movie(self, title: str) -> Movie:
        for movie in self.movies:
            if movie.title.lower() == title.lower():
                return movie
        raise MovieNotFoundError(f"Movie not found: {title}")

    def _rank(self, target: list[float], candidates: list[Movie]) -> list[MovieMatch]:
        matches = [
            MovieMatch(m.title, m.description, cosine_similarity(target, m.embedding))
            for m in candidates
        ]
        matches.sort(key=lambda match: match.similarity, reverse=True)
        return matches[: self.top_k]


# One shared instance: embeddings are computed once per server process.
movie_service = MovieService(
    embedder=OpenAIEmbedder(),
    data_file=settings.MOVIES_DATA_FILE,
    top_k=settings.SEARCH_TOP_K,
)

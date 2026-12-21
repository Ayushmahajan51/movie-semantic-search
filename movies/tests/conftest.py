import json

import pytest

from movies.services import MovieService

MOVIES = [
    {"title": "Interstellar", "description": "astronauts travel through space"},
    {"title": "Gravity", "description": "astronaut stranded in space orbit"},
    {"title": "Finding Nemo", "description": "a fish lost in the ocean"},
    {"title": "John Wick", "description": "a hitman seeks revenge crime"},
]

# Each keyword is one direction; a text's vector counts its keywords.
KEYWORDS = ["space", "ocean", "crime"]


class FakeEmbedder:
    """Deterministic, no network: vector = keyword counts."""

    def __init__(self) -> None:
        self.embed_many_calls: list[list[str]] = []
        self.embed_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        words = text.lower().split()
        return [float(words.count(k)) for k in KEYWORDS]

    def embed(self, text: str) -> list[float]:
        self.embed_calls.append(text)
        return self._vector(text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.embed_many_calls.append(list(texts))
        return [self._vector(t) for t in texts]


@pytest.fixture
def movies_file(tmp_path):
    path = tmp_path / "movies.json"
    path.write_text(json.dumps(MOVIES), encoding="utf-8")
    return path


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def service(embedder, movies_file) -> MovieService:
    return MovieService(embedder, movies_file, top_k=3)

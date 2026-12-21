import json
from types import SimpleNamespace

import pytest

from movies.embeddings import OpenAIEmbedder
from movies.services import MovieNotFoundError, MovieService, cosine_similarity


# --- cosine similarity -----------------------------------------------------

def test_identical_direction_is_one() -> None:
    assert cosine_similarity([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_perpendicular_is_zero() -> None:
    assert cosine_similarity([1, 0], [0, 1]) == 0.0


def test_opposite_is_minus_one() -> None:
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_zero_vector_is_zero() -> None:
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_different_lengths_raise() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


# --- loading ---------------------------------------------------------------

def test_movies_embedded_once_in_one_batch(service, embedder) -> None:
    service.search("space")
    service.search("ocean")
    service.similar_movies("Gravity")

    assert len(embedder.embed_many_calls) == 1  # all descriptions, one call
    assert len(embedder.embed_many_calls[0]) == 4


def test_nothing_embedded_until_first_use(embedder, movies_file) -> None:
    MovieService(embedder, movies_file)
    assert embedder.embed_many_calls == []


def test_real_data_file_is_valid() -> None:
    from django.conf import settings

    data = json.loads(settings.MOVIES_DATA_FILE.read_text(encoding="utf-8"))
    assert len(data) == 30
    assert all(item["title"] and item["description"] for item in data)


# --- search ----------------------------------------------------------------

def test_search_ranks_by_meaning(service, embedder) -> None:
    matches = service.search("lost in space")

    assert [m.title for m in matches[:2]] == ["Interstellar", "Gravity"]
    assert matches[0].similarity == pytest.approx(1.0)
    assert embedder.embed_calls == ["lost in space"]


def test_search_returns_top_k_sorted(service) -> None:
    matches = service.search("ocean")

    assert len(matches) == 3
    assert matches[0].title == "Finding Nemo"
    similarities = [m.similarity for m in matches]
    assert similarities == sorted(similarities, reverse=True)


# --- similar movies --------------------------------------------------------

def test_similar_excludes_the_movie_itself(service) -> None:
    matches = service.similar_movies("Interstellar")

    assert "Interstellar" not in [m.title for m in matches]
    assert matches[0].title == "Gravity"


def test_similar_is_case_insensitive(service) -> None:
    assert service.similar_movies("interstellar")[0].title == "Gravity"


def test_similar_unknown_title_raises(service) -> None:
    with pytest.raises(MovieNotFoundError, match="Movie not found: Nope"):
        service.similar_movies("Nope")


# --- OpenAI embedder -------------------------------------------------------

def test_openai_embedder_batches_and_keeps_order() -> None:
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        # Return out of order to prove we sort by index
        return SimpleNamespace(data=[
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ])

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embedder = OpenAIEmbedder(client=client, model="test-model")  # type: ignore[arg-type]

    assert embedder.embed_many(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert requests == [{"model": "test-model", "input": ["a", "b"]}]


def test_openai_embedder_uses_settings_model(settings) -> None:
    settings.OPENAI_EMBEDDING_MODEL = "from-settings"
    assert OpenAIEmbedder(client=object()).model == "from-settings"  # type: ignore[arg-type]

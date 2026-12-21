import pytest
from rest_framework.test import APIRequestFactory

from movies.views import MovieSearchView, SimilarMoviesView

factory = APIRequestFactory()


def _get(view, path: str, **kwargs):
    response = view(factory.get(path), **kwargs)
    response.render()
    return response


def test_search_returns_json_matches(service) -> None:
    view = MovieSearchView.as_view(service=service)
    response = _get(view, "/movies/search?query=space%20travel")

    assert response.status_code == 200
    assert response["Content-Type"] == "application/json"
    data = response.data
    assert len(data) == 3
    assert set(data[0]) == {"title", "description", "similarity"}
    assert data[0]["title"] in {"Interstellar", "Gravity"}


@pytest.mark.parametrize("path", ["/movies/search", "/movies/search?query=%20%20"])
def test_search_requires_query(service, embedder, path) -> None:
    response = _get(MovieSearchView.as_view(service=service), path)

    assert response.status_code == 400
    assert embedder.embed_calls == []


def test_search_failure_returns_500() -> None:
    class Broken:
        def search(self, query):
            raise RuntimeError("bad key")

    response = _get(MovieSearchView.as_view(service=Broken()), "/movies/search?query=x")

    assert response.status_code == 500
    assert response.data == {"detail": "Unable to search movies right now."}


def test_similar_returns_matches(service) -> None:
    view = SimilarMoviesView.as_view(service=service)
    response = _get(view, "/movies/Interstellar/similar", title="Interstellar")

    assert response.status_code == 200
    assert response.data[0]["title"] == "Gravity"
    assert "Interstellar" not in [m["title"] for m in response.data]


def test_similar_unknown_movie_returns_404(service) -> None:
    view = SimilarMoviesView.as_view(service=service)
    response = _get(view, "/movies/Nope/similar", title="Nope")

    assert response.status_code == 404
    assert response.data == {"detail": "Movie not found: Nope"}


def test_urls_are_wired(client) -> None:
    # No query → 400 before any OpenAI call
    assert client.get("/movies/search").status_code == 400


def test_title_with_spaces_and_colon_routes(client, monkeypatch, service) -> None:
    monkeypatch.setattr(SimilarMoviesView, "service", service)
    response = client.get("/movies/Avengers%3A%20Endgame/similar")
    # Routed to the view (404 only because the fake catalog lacks it)
    assert response.status_code == 404
    assert response.json() == {"detail": "Movie not found: Avengers: Endgame"}


def test_home_page_served(client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    html = b"".join(response.streaming_content).decode()
    assert 'const API_BASE = "/movies"' in html

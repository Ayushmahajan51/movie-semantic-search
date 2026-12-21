import logging

from django.conf import settings
from django.http import FileResponse, HttpRequest
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from .serializers import MovieMatchSerializer
from .services import MovieNotFoundError, MovieService, movie_service

logger = logging.getLogger(__name__)


def home_page(request: HttpRequest) -> FileResponse:
    """GET / — the movie search page (frontend/index.html)."""
    return FileResponse(
        open(settings.BASE_DIR / "frontend" / "index.html", "rb"),
        content_type="text/html; charset=utf-8",
    )


class MovieSearchView(APIView):
    """GET /movies/search?query=space adventure — top matches by meaning."""

    # Swappable for tests: MovieSearchView.as_view(service=fake)
    service: MovieService = movie_service

    def get(self, request: Request) -> Response:
        query = request.query_params.get("query", "").strip()
        if not query:
            return Response(
                {"detail": "The 'query' parameter is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            matches = self.service.search(query)
        except Exception:
            logger.exception("Movie search failed")
            return Response(
                {"detail": "Unable to search movies right now."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(MovieMatchSerializer(matches, many=True).data)


class SimilarMoviesView(APIView):
    """GET /movies/<title>/similar — movies whose descriptions mean something close."""

    service: MovieService = movie_service

    def get(self, request: Request, title: str) -> Response:
        try:
            matches = self.service.similar_movies(title)
        except MovieNotFoundError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_404_NOT_FOUND)
        except Exception:
            logger.exception("Similar movies lookup failed")
            return Response(
                {"detail": "Unable to find similar movies right now."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(MovieMatchSerializer(matches, many=True).data)

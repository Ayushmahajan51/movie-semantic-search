from django.urls import path

from .views import MovieSearchView, SimilarMoviesView

urlpatterns = [
    path("search", MovieSearchView.as_view(), name="movie-search"),
    path("<str:title>/similar", SimilarMoviesView.as_view(), name="similar-movies"),
]

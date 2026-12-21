from django.urls import include, path

from movies.views import home_page

urlpatterns = [
    path("", home_page, name="home"),
    path("movies/", include("movies.urls")),
]

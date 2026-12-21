# Movie semantic search (Django REST Framework)

A Django REST Framework app that finds movies by **meaning**, not keywords, using OpenAI embeddings and
cosine similarity over a catalog of 30 movies.

## How it works

1. On the first request, every movie description in `movies/data/movies.json`
   is turned into an embedding (a vector of 1536 numbers) in **one** batched
   call to `text-embedding-3-small`, and kept in memory.
2. **Search:** the query is embedded too, compared with every movie using
   cosine similarity, and the top 3 are returned.
3. **Similar movies:** the chosen movie's vector is compared with all the
   others (excluding itself).

## Project layout

| File | Role |
| --- | --- |
| `movies/services.py` | `MovieService` and `cosine_similarity`: load, search, rank |
| `movies/embeddings.py` | `OpenAIEmbedder`: text to vectors via OpenAI |
| `movies/views.py` + `movies/urls.py` | HTTP endpoints |
| `movies/serializers.py` | JSON shape of a match |
| `frontend/index.html` | search page, served at `/` |

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then set OPENAI_API_KEY
python manage.py runserver  # http://localhost:8081
```

Open **http://localhost:8081/** for the search page.

## API

```bash
curl "http://localhost:8081/movies/search?query=space%20survival"
curl "http://localhost:8081/movies/Inception/similar"
```

Each returns the top 3 as JSON:

```json
[{"title": "The Martian", "description": "...", "similarity": 0.422}]
```

| Case | Status |
| --- | --- |
| Success | 200 |
| Missing `query` | 400 |
| Unknown movie title | 404 |
| OpenAI call fails | 500 |

## Tests

```bash
pytest
```

The tests use a fake embedder and make no paid API calls.

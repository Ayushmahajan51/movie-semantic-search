"""Turn text into embedding vectors with the OpenAI embeddings API.

An embedding is a long list of numbers (1536 for text-embedding-3-small) that
captures the *meaning* of a text. Texts with similar meaning get vectors that
point in similar directions, even if they share no words.
"""
from django.conf import settings
from openai import OpenAI


class OpenAIEmbedder:
    def __init__(self, client: OpenAI | None = None, model: str | None = None) -> None:
        self._client = client
        self._model = model

    @property
    def client(self) -> OpenAI:
        # Created on first use, so importing this module needs no API key.
        if self._client is None:
            self._client = OpenAI()  # reads OPENAI_API_KEY from the environment
        return self._client

    @property
    def model(self) -> str:
        return self._model or settings.OPENAI_EMBEDDING_MODEL

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts in ONE API call instead of one call per text."""
        response = self.client.embeddings.create(model=self.model, input=texts)
        # Results come back with an index; sort to be sure they match `texts`.
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]

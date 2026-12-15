"""The one place an OpenAI client is built, shared by generation and embeddings."""

from openai import OpenAI

from rag.config import Settings


def make_client(settings: Settings) -> OpenAI:
    """OpenAI client with an explicit timeout and retries (429/5xx, with backoff)."""
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set: add it to .env (see .env.example)")
    return OpenAI(api_key=settings.openai_api_key.get_secret_value(), timeout=60.0, max_retries=2)

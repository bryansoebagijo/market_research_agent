"""
The reasoning model (Gemini) as a LangChain chat model.

Kept in one place so every node shares the same configured model, and so swapping
providers later is a one-file change. LangGraph nodes call this to think.
"""

import logging
from functools import lru_cache
from urllib.parse import urlparse

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def gemini_base_url() -> str | None:
    """The logging proxy's address if one is configured AND running, else None (= Google directly).

    Checked once per process. Falling back instead of failing means a stopped proxy
    never breaks the agent - you just lose the log for that run.
    """
    proxy = settings.google_gemini_base_url
    if not proxy:
        return None
    parts = urlparse(proxy)
    try:
        httpx.get(f"{parts.scheme}://{parts.netloc}/_proxy/health", timeout=2).raise_for_status()
        return proxy
    except httpx.HTTPError:
        log.warning("GOOGLE_GEMINI_BASE_URL is set but the proxy isn't running; calling Gemini directly.")
        return None


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Return a shared Gemini chat model. Low temperature = steadier reasoning."""
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env "
            "(free key at https://aistudio.google.com/apikey)."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=temperature,
        base_url=gemini_base_url(),  # None = Google's normal address
    )


def to_text(message) -> str:
    """Extract plain text from an LLM reply.

    Gemini 3.x returns `content` as a list of content blocks rather than a plain
    string, so we normalize both shapes to a string.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)

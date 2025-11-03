import os
from typing import List, Tuple, Optional

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables from .env once at import time
load_dotenv()


def _get_env_var(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def get_config() -> dict:
    """Read embedding config from environment variables.

    Expected variables:
    - OPENAI_BASE_URL
    - OPENAI_API_KEY
    - EMBEDDING_MODEL (default: BAAI/bge-m3)
    """
    return {
        "base_url": _get_env_var("OPENAI_BASE_URL"),
        "api_key": _get_env_var("OPENAI_API_KEY"),
        "model": _get_env_var("EMBEDDING_MODEL", "BAAI/bge-m3"),
    }


@st.cache_resource(show_spinner=False)
def get_client(base_url: str, api_key: str) -> OpenAI:
    """Create and cache an OpenAI-compatible client."""
    return OpenAI(base_url=base_url, api_key=api_key)


@st.cache_data(show_spinner=False)
def _embed_texts_cached(texts: Tuple[str, ...], model: str, base_url: str, api_key: str) -> list[list[float]]:
    client = get_client(base_url, api_key)
    response = client.embeddings.create(model=model, input=list(texts))
    return [d.embedding for d in response.data]


def embed_texts(texts: List[str], model: str, base_url: str, api_key: str) -> list[list[float]]:
    """Embed a list of texts; cached by (texts, model, base_url, api_key)."""
    # Convert to tuple for cache key stability
    return _embed_texts_cached(tuple(texts), model, base_url, api_key)


def embed_text(text: str, model: str, base_url: str, api_key: str) -> list[float]:
    return embed_texts([text], model, base_url, api_key)[0]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)



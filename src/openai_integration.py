"""Small, bounded OpenAI HTTP adapters; authorization stays in decision.py."""

from collections.abc import Mapping
from functools import lru_cache
import math
from pathlib import Path

from dotenv import dotenv_values
import httpx
from langchain_core.embeddings import Embeddings

ROOT = Path(__file__).resolve().parents[1]


def settings(environ=None, env_file=None):
    import os
    values = dict(dotenv_values(env_file or ROOT / '.env'))
    values.update(os.environ if environ is None else environ)
    return values


class OpenAIEmbeddings(Embeddings):
    """Batch document embeddings; reuse identical query embeddings per process.

    No automatic retries. No credential, request headers or response body is
    included in raised exceptions. Uses the existing HTTPX dependency.
    """
    def __init__(self, *, model, base_url, api_key):
        self.model = model.removeprefix('openai:')
        if self.model != 'text-embedding-3-small':
            raise ValueError('This demo uses text-embedding-3-small only')
        if not api_key or api_key.startswith('<'):
            raise ValueError('Set OPENAI_API_KEY in the private .env file')
        if base_url.rstrip('/') != 'https://api.openai.com/v1':
            raise ValueError('This adapter sends keys only to the official OpenAI endpoint')
        self._key = api_key
        self._endpoint = base_url.rstrip('/')
        self.calls = 0
        self.tokens = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                self._endpoint + '/embeddings',
                headers={'Authorization': 'Bearer ' + self._key},
                json={'model': self.model, 'input': texts}, timeout=30.0,
            )
            response.raise_for_status()
            payload = response.json()
            items = sorted(payload['data'], key=lambda item: item['index'])
            if [item['index'] for item in items] != list(range(len(texts))):
                raise ValueError('Embedding response indices do not match input')
            vectors = [item['embedding'] for item in items]
            if any(len(vector) != 1536 or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector) for vector in vectors):
                raise ValueError('Invalid embedding vectors')
        except Exception:
            raise RuntimeError('OpenAI embedding request failed; check credentials, credits and connectivity') from None
        self.calls += 1
        self.tokens += int(payload.get('usage', {}).get('total_tokens', 0))
        return vectors

    @lru_cache(maxsize=16)
    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def configured_embeddings(*, model, base_url, environ=None, env_file=None):
    values = settings(environ, env_file)
    return OpenAIEmbeddings(model=model, base_url=base_url, api_key=values.get('OPENAI_API_KEY', ''))


def response_draft(canonical_message: str, *, environ=None, env_file=None):
    """One small wording-only request. It has no tools and never changes state.

    The caller keeps the verified deterministic customer_message as authoritative.
    Generated wording is a separately labeled draft, not execution confirmation.
    """
    values = settings(environ, env_file)
    key = values.get('OPENAI_API_KEY', '')
    model = values.get('CHAT_MODEL', 'gpt-6-luna')
    if not key:
        return {'status': 'unavailable', 'model': model, 'text': None}
    try:
        response = httpx.post(
            'https://api.openai.com/v1/responses',
            headers={'Authorization': 'Bearer ' + key},
            json={
                'model': model, 'store': False, 'max_output_tokens': 180,
                'reasoning': {'effort': 'none'},
                'instructions': 'Rephrase the supplied verified support message concisely. Preserve every fact, synthetic-demo disclaimer, uncertainty and reference ID. Add no actions, promises, amounts or claims. You cannot choose or execute actions.',
                'input': canonical_message,
            }, timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
        text = ''.join(part['text'] for item in payload.get('output', []) if item.get('type') == 'message'
                       for part in item.get('content', []) if part.get('type') == 'output_text').strip()
        if payload.get('status') != 'completed' or not text:
            raise ValueError('Incomplete response')
        return {'status': 'draft', 'model': model, 'text': text, 'usage': payload.get('usage', {})}
    except Exception:
        return {'status': 'unavailable', 'model': model, 'text': None,
                'error': 'Response generation failed; the verified deterministic message is preserved.'}

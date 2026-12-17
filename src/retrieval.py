"""Validated policy passages and PGVector retrieval; no support decisions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import yaml

from .orders import EVALUATION_DATE

POLICY_DIRECTORY = Path(__file__).resolve().parents[1] / 'policies'
REQUIRED_SOURCES = {'delivery_policy', 'refund_policy', 'service_ownership'}


class PolicyError(ValueError):
    """Missing, malformed or ambiguous policy corpus."""


class RetrievalError(RuntimeError):
    """Indexing/search failed, or the store returned an invalid passage."""


class EmptyRetrievalError(RetrievalError):
    """No applicable passages were returned; callers must handle explicitly."""


class ConfigurationError(ValueError):
    """Retrieval configuration or embedding adapter is unavailable."""


class _MetadataLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently accepting the last one."""


def _unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise PolicyError('Metadata keys must be unique strings')
        result[key] = loader.construct_object(value_node)
    return result


_MetadataLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_policy_documents(
    directory: str | Path = POLICY_DIRECTORY,
    evaluation_date: date = EVALUATION_DATE,
) -> list[Document]:
    """Validate every Markdown policy, then return only applicable passages.

    Exactly one current, effective revision per source is required. Outdated
    metadata is validated too. Future revisions are excluded; historical current
    flags are not reconstructed. Missing required policy families fail closed.
    """
    if type(evaluation_date) is not date:
        raise TypeError('evaluation_date must be a calendar date')
    files = sorted(Path(directory).glob('*.md'))
    if not files:
        raise PolicyError('No policy Markdown files found')
    seen = set()
    active = {}
    for path in files:
        try:
            text = path.read_text(encoding='utf-8')
            match = re.fullmatch(r'---\n(.*?)\n---\n(.*)', text, re.DOTALL)
            if match is None:
                raise PolicyError('Missing YAML front matter delimiters')
            metadata = yaml.load(match[1], Loader=_MetadataLoader)
            required = {'source_id', 'version', 'effective_date', 'current'}
            if not isinstance(metadata, dict) or set(metadata) != required:
                raise PolicyError('Metadata must contain exactly source_id, version, effective_date, current')
            source, version = metadata['source_id'], metadata['version']
            if not isinstance(source, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', source):
                raise PolicyError('source_id must be a lowercase policy identifier')
            if type(version) is not int or version < 1:
                raise PolicyError('version must be a positive integer')
            if type(metadata['current']) is not bool:
                raise PolicyError('current must be a YAML boolean')
            effective = metadata['effective_date']
            if isinstance(effective, str):
                effective = date.fromisoformat(effective)
                if effective.isoformat() != metadata['effective_date']:
                    raise PolicyError('effective_date must use YYYY-MM-DD')
            if type(effective) is not date:
                raise PolicyError('effective_date must be a calendar date')
            body = match[2].strip()
            if not body or not re.sub(r'(?m)^#+[^\n]*', '', body).strip():
                raise PolicyError('Policy body must contain prose')
            key = (source, version)
            if key in seen:
                raise PolicyError(f'Duplicate policy revision: {source} v{version}')
            seen.add(key)
            if not metadata['current'] or effective > evaluation_date:
                continue
            if source in active:
                raise PolicyError(f'Conflicting current versions for {source}')
            metadata = dict(metadata, effective_date=effective.isoformat(), filename=path.name)
            active[source] = (metadata, body)
        except (OSError, ValueError, yaml.YAMLError, TypeError) as exc:
            raise PolicyError(f'{path.name}: {exc}') from exc
    missing = REQUIRED_SOURCES - active.keys()
    if missing:
        raise PolicyError('Missing applicable policies: ' + ', '.join(sorted(missing)))
    documents = []
    for source in sorted(active):
        metadata, body = active[source]
        # Policies are short: blank-line passages retain the document heading.
        heading = ''
        passage_body = body
        if body.startswith('# '):
            heading, _, passage_body = body.partition('\n')
        blocks = re.split(r'\n\s*\n', passage_body.strip())
        for index, block in enumerate(blocks):
            content = (heading + '\n\n' + block).strip()
            identity = json.dumps([source, metadata['version'], metadata['effective_date'], body, index])
            passage_id = hashlib.sha256(identity.encode()).hexdigest()
            documents.append(Document(page_content=content, metadata=dict(
                metadata, passage_index=index, passage_id=passage_id,
            )))
    return documents


@dataclass(frozen=True)
class RetrievalConfig:
    connection: str = field(repr=False)
    collection: str
    endpoint: str = field(repr=False)
    embedding_model: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, env_file: str | Path | None = None):
        """Read .env plus environment; environment wins. Never log secrets."""
        from dotenv import dotenv_values
        values = dict(dotenv_values(env_file or POLICY_DIRECTORY.parent / '.env'))
        values.update(os.environ if environ is None else environ)
        names = ('POSTGRES_CONNECTION_STRING', 'PGVECTOR_COLLECTION', 'MODEL_ENDPOINT', 'EMBEDDING_MODEL')
        missing = [name for name in names if not values.get(name) or '<' in values[name]]
        if missing:
            raise ConfigurationError('Missing configuration: ' + ', '.join(missing))
        connection, collection, endpoint, model = (values[name].strip() for name in names)
        if connection.startswith('postgresql://'):
            connection = connection.replace('postgresql://', 'postgresql+psycopg://', 1)
        if not connection.startswith('postgresql+psycopg://'):
            raise ConfigurationError('Use a postgresql+psycopg:// connection string')
        if not endpoint.startswith(('http://', 'https://')):
            raise ConfigurationError('MODEL_ENDPOINT must be an HTTP(S) URL')
        if not all((collection, model)):
            raise ConfigurationError('Collection and embedding model must be nonempty')
        return cls(connection, collection, endpoint, model)


class PolicyRetriever:
    """Index and search an immutable, validated snapshot of local policies.

    vector_store injection supports offline mocks. Production uses from_env().
    Recreate this object after policy edits. Old database passages need not be
    deleted: the exact local passage allowlist excludes them before ranking.
    """

    def __init__(self, vector_store, directory=POLICY_DIRECTORY, evaluation_date=EVALUATION_DATE):
        self.documents = load_policy_documents(directory, evaluation_date)
        self.vector_store = vector_store
        self.evaluation_date = evaluation_date
        self._allowed = {d.metadata['passage_id']: d for d in self.documents}

    @classmethod
    def from_env(
        cls, directory=POLICY_DIRECTORY, evaluation_date=EVALUATION_DATE, *,
        environ=None, env_file=None,
        embeddings_factory: Callable[..., Embeddings] | None = None,
        vector_store_factory=None,
    ):
        """Configure PGVector and a provider-selected LangChain embedding model.

        Default EMBEDDING_MODEL uses provider:model; its integration package
        must be installed separately. MODEL_ENDPOINT is passed as base_url.
        For other provider-specific endpoint options, inject embeddings_factory
        accepting model and base_url. Authentication stays with the adapter's
        environment configuration. No chat model or response generation occurs.
        """
        result = cls(None, directory, evaluation_date)  # Validate before connecting.
        config = RetrievalConfig.from_env(environ, env_file)
        try:
            if embeddings_factory is None:
                if ':' not in config.embedding_model:
                    raise ConfigurationError('EMBEDDING_MODEL must use provider:model or supply embeddings_factory')
                if config.embedding_model == 'openai:text-embedding-3-small':
                    from .openai_integration import configured_embeddings
                    embeddings_factory = lambda **kwargs: configured_embeddings(
                        **kwargs, environ=environ, env_file=env_file,
                    )
                else:
                    from langchain.embeddings import init_embeddings
                    embeddings_factory = init_embeddings
            embeddings = embeddings_factory(model=config.embedding_model, base_url=config.endpoint)
        except ConfigurationError:
            raise
        except Exception as exc:
            raise ConfigurationError('Embedding adapter initialization failed; check provider configuration') from exc
        try:
            if vector_store_factory is None:
                from langchain_postgres import PGVector
                vector_store_factory = PGVector
            result.vector_store = vector_store_factory(
                embeddings=embeddings, connection=config.connection,
                collection_name=config.collection, use_jsonb=True,
                create_extension=False, pre_delete_collection=False,
            )
        except Exception as exc:
            raise RetrievalError('PGVector initialization failed') from exc
        return result

    def index(self) -> int:
        """Upsert current passages with deterministic IDs; no collection deletion."""
        try:
            self.vector_store.add_documents(
                documents=self.documents, ids=list(self._allowed),
            )
        except Exception as exc:
            raise RetrievalError('Policy indexing failed; database or embeddings unavailable') from exc
        return len(self.documents)

    def retrieve(self, query: str, k: int = 4, source_id: str | None = None) -> list[Document]:
        """Semantic search with metadata filtering BEFORE database ranking.

        Returned Documents retain source_id, version and passage identity.
        Errors never fall back to obsolete policies or fabricate passages.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be nonempty')
        if type(k) is not int or k < 1:
            raise ValueError('k must be a positive integer')
        allowed = {key: doc for key, doc in self._allowed.items()
                   if source_id is None or doc.metadata['source_id'] == source_id}
        if not allowed:
            raise PolicyError(f'No applicable policy for source_id: {source_id}')
        filters = {'$and': [
            {'current': {'$eq': True}},
            {'effective_date': {'$lte': self.evaluation_date.isoformat()}},
            {'passage_id': {'$in': list(allowed)}},
        ]}
        try:
            documents = self.vector_store.similarity_search(query=query, k=k, filter=filters)
        except Exception as exc:
            raise RetrievalError('Policy retrieval failed; database or embeddings unavailable') from exc
        if not documents:
            raise EmptyRetrievalError('No applicable policy passages returned')
        for doc in documents:
            if not isinstance(doc, Document):
                raise RetrievalError('Vector store returned an invalid policy passage')
            expected = allowed.get(doc.metadata.get('passage_id'))
            if expected is None or doc.metadata != expected.metadata or doc.page_content != expected.page_content:
                raise RetrievalError('Vector store returned a passage outside the validated policy snapshot')
        return documents

"""Explicit low-cost indexing for the separate live PGVector database.

Run once after starting compose.live.yaml and providing OPENAI_API_KEY in .env.
Only missing/changed current passages are embedded; repeat runs cost no API call
when the existing passage contents and metadata match.
"""

import json

from .retrieval import PolicyRetriever


def index_current_policies(retriever):
    documents = retriever.documents
    ids = [document.metadata['passage_id'] for document in documents]
    store = retriever.vector_store
    existing = {document.id: document for document in store.get_by_ids(ids)}
    missing = [document for document in documents if (
        document.metadata['passage_id'] not in existing
        or existing[document.metadata['passage_id']].metadata != document.metadata
        or existing[document.metadata['passage_id']].page_content != document.page_content
    )]
    if missing:
        store.add_documents(documents=missing, ids=[doc.metadata['passage_id'] for doc in missing])
    confirmed = {doc.id: doc for doc in store.get_by_ids(ids)}
    if any(key not in confirmed or confirmed[key].metadata != doc.metadata or confirmed[key].page_content != doc.page_content for key, doc in zip(ids, documents)):
        raise RuntimeError('Database did not confirm the current policy passages')
    embeddings = store.embeddings
    return {
        'integration': 'real_pgvector_and_openai',
        'indexed_now': len(missing), 'already_current': len(documents) - len(missing),
        'verified_current_passages': len(confirmed),
        'policies': [{'source_id': source, 'version': version} for source, version in sorted({
            (doc.metadata['source_id'], doc.metadata['version']) for doc in documents
        })],
        'embedding_api_calls': getattr(embeddings, 'calls', None),
        'embedding_tokens': getattr(embeddings, 'tokens', None),
    }


def main():
    try:
        report = index_current_policies(PolicyRetriever.from_env())
    except Exception:
        print(json.dumps({'status': 'indexing_failed', 'message': 'Check the separate database, vector extension, private API key and connectivity. Credentials and upstream error bodies are deliberately not printed.'}, indent=2))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

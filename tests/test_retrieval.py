"""Real LangChain Documents; all vector store and endpoint calls are MOCKED.

These tests verify retrieval contracts and filtering, not semantic ranking or
live PGVector/embedding integration. No network or database calls are made.
"""

from datetime import date
import inspect
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
import yaml

from src.retrieval import (
    ConfigurationError, EmptyRetrievalError, POLICY_DIRECTORY, PolicyError,
    PolicyRetriever, RetrievalConfig, RetrievalError, load_policy_documents,
)


class PolicyLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / 'policies'
        shutil.copytree(POLICY_DIRECTORY, self.directory)
        self.delivery = self.directory / 'delivery_policy_v2.md'

    def edit(self, old, new):
        self.delivery.write_text(self.delivery.read_text().replace(old, new))

    def test_metadata_and_real_langchain_documents(self):
        documents = load_policy_documents(self.directory)
        self.assertGreater(len(documents), 3)
        self.assertTrue(all(isinstance(doc, Document) for doc in documents))
        revisions = {(doc.metadata['source_id'], doc.metadata['version']) for doc in documents}
        self.assertEqual(revisions, {('delivery_policy', 2), ('refund_policy', 1), ('service_ownership', 1)})
        for doc in documents:
            self.assertIs(doc.metadata['current'], True)
            self.assertEqual(doc.metadata['effective_date'], '2026-12-01')
            self.assertTrue(doc.page_content.startswith('# '))
            self.assertTrue(doc.metadata['filename'].endswith('.md'))
        self.assertEqual(len({doc.metadata['passage_id'] for doc in documents}), len(documents))

    def test_heading_without_blank_line_preserves_first_passage(self):
        self.edit('# Delivery policy v2 — current synthetic policy\n\n', '# Delivery policy v2 — current synthetic policy\n')
        docs = load_policy_documents(self.directory)
        self.assertTrue(any('An order is overdue only when' in d.page_content for d in docs))

    def test_delivery_versions_share_logical_source(self):
        metadata = []
        for name in ('delivery_policy_v1.md', 'delivery_policy_v2.md'):
            header = (self.directory / name).read_text().split('---')[1]
            metadata.append(yaml.safe_load(header))
        self.assertEqual([m['source_id'] for m in metadata], ['delivery_policy', 'delivery_policy'])
        self.assertEqual([m['current'] for m in metadata], [False, True])
        self.assertEqual([m['version'] for m in metadata], [1, 2])

    def test_outdated_policy_content_is_excluded(self):
        documents = load_policy_documents(self.directory)
        self.assertFalse(any(d.metadata['filename'] == 'delivery_policy_v1.md' for d in documents))
        self.assertFalse(any('automatic full refund' in d.page_content for d in documents))

    def test_missing_directory_and_empty_directory(self):
        for directory in (self.directory / 'absent', Path(self.temp.name)):
            with self.subTest(directory=directory):
                with self.assertRaisesRegex(PolicyError, 'No policy Markdown'):
                    load_policy_documents(directory)

    def test_missing_required_family(self):
        (self.directory / 'refund_policy_v1.md').unlink()
        with self.assertRaisesRegex(PolicyError, 'refund_policy'):
            load_policy_documents(self.directory)

    def test_missing_front_matter_and_body(self):
        original = self.delivery.read_text()
        for text in ('# No metadata\n', original.split('\n---\n')[0] + '\n---\n', original.split('\n---\n')[0] + '\n---\n# Title only\n'):
            with self.subTest(text=text):
                self.delivery.write_text(text)
                with self.assertRaises(PolicyError):
                    load_policy_documents(self.directory)

    def test_missing_and_malformed_metadata(self):
        original = self.delivery.read_text()
        changes = [
            ('source_id: delivery_policy\n', ''),
            ('source_id: delivery_policy', 'source_id: Bad ID'),
            ('version: 2', 'version: 0'),
            ('version: 2', 'version: true'),
            ('version: 2', 'version: "2"'),
            ('effective_date: 2026-12-01', 'effective_date: 2026-02-30'),
            ('effective_date: 2026-12-01', 'effective_date: "20261201"'),
            ('effective_date: 2026-12-01', 'effective_date: 2026-12-01T00:00:00'),
            ('current: true', 'current: "true"'),
            ('current: true', 'current: 1'),
            ('version: 2', 'version: [unterminated'),
            ('version: 2', 'version: 2\nversion: 3'),
            ('source_id: delivery_policy', 'source_id: null'),
            ('current: true', 'current: true\nunexpected: value'),
        ]
        for old, new in changes:
            with self.subTest(new=new):
                self.delivery.write_text(original.replace(old, new))
                with self.assertRaises(PolicyError):
                    load_policy_documents(self.directory)

    def test_even_outdated_metadata_must_be_valid(self):
        path = self.directory / 'delivery_policy_v1.md'
        path.write_text(path.read_text().replace('version: 1', 'version: -1'))
        with self.assertRaisesRegex(PolicyError, 'positive integer'):
            load_policy_documents(self.directory)

    def test_duplicate_revision_is_rejected(self):
        shutil.copy(self.delivery, self.directory / 'duplicate.md')
        with self.assertRaisesRegex(PolicyError, 'Duplicate policy revision'):
            load_policy_documents(self.directory)

    def test_conflicting_current_versions_are_rejected(self):
        path = self.directory / 'delivery_policy_v1.md'
        path.write_text(path.read_text().replace('current: false', 'current: true'))
        with self.assertRaisesRegex(PolicyError, 'Conflicting current versions'):
            load_policy_documents(self.directory)

    def test_future_policy_is_excluded_and_effective_day_is_included(self):
        future = self.delivery.read_text().replace('version: 2', 'version: 3').replace('2026-12-01', '2027-01-01')
        (self.directory / 'delivery_policy_v3.md').write_text(future)
        self.assertEqual({d.metadata['version'] for d in load_policy_documents(self.directory) if d.metadata['source_id'] == 'delivery_policy'}, {2})
        self.assertTrue(load_policy_documents(self.directory, date(2026,12,1)))
        with self.assertRaisesRegex(PolicyError, 'Missing applicable'):
            load_policy_documents(self.directory, date(2026,11,30))


class MockedVectorRetrievalTests(unittest.TestCase):
    """Only PGVector call contracts are verified; returned ranking is mocked."""

    def setUp(self):
        self.store = Mock(spec=PGVector)
        self.retriever = PolicyRetriever(self.store)

    def test_index_only_current_passages_with_stable_ids(self):
        count = self.retriever.index()
        self.assertEqual(count, len(self.retriever.documents))
        first_call = self.store.add_documents.call_args.kwargs
        self.retriever.index()
        self.assertEqual(first_call, self.store.add_documents.call_args.kwargs)
        self.assertTrue(all(d.metadata['current'] for d in first_call['documents']))
        self.assertFalse(any(d.metadata['filename'] == 'delivery_policy_v1.md' for d in first_call['documents']))
        self.assertEqual(first_call['ids'], [d.metadata['passage_id'] for d in first_call['documents']])
        # Bind against the installed PGVector API without connecting to a database.
        inspect.signature(PGVector.add_documents).bind(self.store, **first_call)

    def test_mocked_delivery_and_refund_retrieval_with_pre_search_filter(self):
        for source, query, version in (('delivery_policy', 'Overdue shipment investigation', 2), ('refund_policy', 'Requirements for a lost shipment refund', 1)):
            with self.subTest(source=source):
                expected = [d for d in self.retriever.documents if d.metadata['source_id'] == source]
                self.store.similarity_search.return_value = expected[:2]
                result = self.retriever.retrieve(query, k=2, source_id=source)
                self.assertEqual(result, expected[:2])
                self.assertTrue(all(d.metadata['source_id'] == source and d.metadata['version'] == version for d in result))
                kwargs = self.store.similarity_search.call_args.kwargs
                filters = kwargs['filter']['$and']
                self.assertIn({'current': {'$eq': True}}, filters)
                self.assertIn({'effective_date': {'$lte': '2026-12-16'}}, filters)
                self.assertIn({'passage_id': {'$in': [d.metadata['passage_id'] for d in expected]}}, filters)
                inspect.signature(PGVector.similarity_search).bind(self.store, **kwargs)

    def test_unscoped_query_searches_all_current_sources(self):
        self.store.similarity_search.return_value = self.retriever.documents[:1]
        self.retriever.retrieve('policy')
        filters = self.store.similarity_search.call_args.kwargs['filter']['$and']
        self.assertEqual(filters[2]['passage_id']['$in'], [d.metadata['passage_id'] for d in self.retriever.documents])

    def test_empty_results_are_explicit(self):
        self.store.similarity_search.return_value = []
        with self.assertRaises(EmptyRetrievalError):
            self.retriever.retrieve('unknown topic')

    def test_simulated_database_search_and_index_failure(self):
        for operation in ('index', 'retrieve'):
            with self.subTest(operation=operation):
                store = Mock(spec=PGVector)
                store.add_documents.side_effect = ConnectionError('simulated DB failure')
                store.similarity_search.side_effect = ConnectionError('simulated DB failure')
                retriever = PolicyRetriever(store)
                with self.assertRaises(RetrievalError) as caught:
                    retriever.index() if operation == 'index' else retriever.retrieve('delivery')
                self.assertIsInstance(caught.exception.__cause__, ConnectionError)

    def test_results_outside_snapshot_are_rejected(self):
        doc = self.retriever.documents[0]
        for altered in (
            Document(page_content=doc.page_content, metadata=dict(doc.metadata, version=1, current=False)),
            Document(page_content='unexpected content', metadata=doc.metadata),
            Document(page_content=doc.page_content, metadata={}),
        ):
            with self.subTest(metadata=altered.metadata):
                self.store.similarity_search.return_value = [altered]
                with self.assertRaisesRegex(RetrievalError, 'outside the validated'):
                    self.retriever.retrieve('delivery')

    def test_invalid_query_k_and_unknown_source(self):
        for query, k in (('',4), (' ',4), ('delivery',0), ('delivery',True)):
            with self.subTest(query=query, k=k):
                with self.assertRaises(ValueError):
                    self.retriever.retrieve(query, k)
        with self.assertRaises(PolicyError):
            self.retriever.retrieve('delivery', source_id='absent')
        self.store.similarity_search.assert_not_called()

    def test_content_edit_changes_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'policies'
            shutil.copytree(POLICY_DIRECTORY, directory)
            path = directory / 'delivery_policy_v2.md'
            path.write_text(path.read_text() + '\nAdditional synthetic clarification.\n')
            updated = PolicyRetriever(self.store, directory)
        old_ids = {d.metadata['passage_id'] for d in self.retriever.documents if d.metadata['source_id'] == 'delivery_policy'}
        new_ids = {d.metadata['passage_id'] for d in updated.documents if d.metadata['source_id'] == 'delivery_policy'}
        self.assertFalse(old_ids & new_ids)


class RetrievalConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            'POSTGRES_CONNECTION_STRING': 'postgresql://user:fictional@localhost/test',
            'PGVECTOR_COLLECTION': 'synthetic_policies',
            'MODEL_ENDPOINT': 'https://embedding.invalid/v1',
            'EMBEDDING_MODEL': 'provider:fictional-model',
        }

    def test_environment_config_and_dotenv_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text('PGVECTOR_COLLECTION=from_file\n')
            config = RetrievalConfig.from_env(self.env, env_file)
            self.assertEqual(config.collection, 'synthetic_policies')
            self.assertTrue(config.connection.startswith('postgresql+psycopg://'))
            self.assertNotIn('fictional@', repr(config))

    def test_missing_placeholder_and_invalid_configuration(self):
        for key, value in (('EMBEDDING_MODEL', ''), ('MODEL_ENDPOINT', '<model-endpoint-url>'), ('MODEL_ENDPOINT','ftp://invalid'), ('POSTGRES_CONNECTION_STRING','sqlite://'), ('PGVECTOR_COLLECTION', ' ')):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ConfigurationError):
                    RetrievalConfig.from_env(dict(self.env, **{key: value}))

    def test_mocked_factories_receive_environment_configuration(self):
        embeddings = Mock(spec=Embeddings)
        embedding_factory, store_factory = Mock(return_value=embeddings), Mock()
        result = PolicyRetriever.from_env(environ=self.env, embeddings_factory=embedding_factory, vector_store_factory=store_factory)
        embedding_factory.assert_called_once_with(model=self.env['EMBEDDING_MODEL'], base_url=self.env['MODEL_ENDPOINT'])
        store_factory.assert_called_once_with(embeddings=embeddings, connection='postgresql+psycopg://user:fictional@localhost/test', collection_name='synthetic_policies', use_jsonb=True, create_extension=False, pre_delete_collection=False)
        self.assertIs(result.vector_store, store_factory.return_value)
        inspect.signature(PGVector).bind(**store_factory.call_args.kwargs)

    def test_default_langchain_embedding_factory_is_called_with_config(self):
        with patch('langchain.embeddings.init_embeddings') as embeddings:
            PolicyRetriever.from_env(environ=self.env, vector_store_factory=Mock())
            embeddings.assert_called_once_with(model=self.env['EMBEDDING_MODEL'], base_url=self.env['MODEL_ENDPOINT'])

    def test_missing_provider_is_configuration_error(self):
        with self.assertRaisesRegex(ConfigurationError, 'provider:model'):
            PolicyRetriever.from_env(environ=dict(self.env, EMBEDDING_MODEL='unqualified'), vector_store_factory=Mock())

    def test_simulated_database_initialization_failure(self):
        with self.assertRaisesRegex(RetrievalError, 'PGVector initialization'):
            PolicyRetriever.from_env(environ=self.env, embeddings_factory=Mock(), vector_store_factory=Mock(side_effect=ConnectionError('simulated DB failure')))

    def test_simulated_embedding_initialization_failure(self):
        with self.assertRaises(ConfigurationError):
            PolicyRetriever.from_env(environ=self.env, embeddings_factory=Mock(side_effect=RuntimeError('simulated endpoint failure')), vector_store_factory=Mock())

    def test_missing_policies_fail_before_connecting(self):
        factory = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PolicyError):
                PolicyRetriever.from_env(directory=tmp, environ=self.env, vector_store_factory=factory)
        factory.assert_not_called()


if __name__ == '__main__':
    unittest.main()

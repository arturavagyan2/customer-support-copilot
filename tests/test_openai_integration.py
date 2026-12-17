"""Offline regression tests for new OpenAI boundaries; no paid API calls."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from src.live_setup import index_current_policies
from src.openai_integration import OpenAIEmbeddings, response_draft
from src.retrieval import load_policy_documents


class OpenAIIntegrationTests(unittest.TestCase):
    def embeddings(self):
        return OpenAIEmbeddings(model='openai:text-embedding-3-small', base_url='https://api.openai.com/v1', api_key='unit-test-placeholder')

    def response(self, count=1):
        return Mock(json=Mock(return_value={'data':[{'index':i,'embedding':[0.1]*1536} for i in range(count)],'usage':{'total_tokens':7}}))

    def test_batch_embeddings_use_requested_model_and_one_request(self):
        response=self.response(2)
        with patch('src.openai_integration.httpx.post',return_value=response) as post:
            embeddings=self.embeddings()
            self.assertEqual(len(embeddings.embed_documents(['one','two'])),2)
            self.assertEqual(post.call_count,1)
            self.assertEqual(post.call_args.kwargs['json']['model'],'text-embedding-3-small')
            self.assertEqual(post.call_args.kwargs['json']['input'],['one','two'])
            self.assertEqual(embeddings.tokens,7)

    def test_identical_query_embeddings_are_reused_across_policy_searches(self):
        with patch('src.openai_integration.httpx.post',return_value=self.response()) as post:
            embeddings=self.embeddings()
            for _ in range(3):
                embeddings.embed_query('My order is delayed.')
            self.assertEqual(post.call_count,1)
            self.assertEqual(embeddings.calls,1)

    def test_malformed_embeddings_and_errors_do_not_expose_credentials(self):
        for payload in ({'data':[]},{'data':[{'index':1,'embedding':[0.1]*1536}]},{'data':[{'index':0,'embedding':[0.1]}]}):
            with self.subTest(payload_size=len(payload['data'])):
                with patch('src.openai_integration.httpx.post',return_value=Mock(json=Mock(return_value=payload))):
                    with self.assertRaises(RuntimeError) as caught:
                        self.embeddings().embed_query('test')
                    self.assertNotIn('unit-test-placeholder',str(caught.exception))
        with patch('src.openai_integration.httpx.post',side_effect=RuntimeError('unit-test-placeholder')):
            with self.assertRaises(RuntimeError) as caught:
                self.embeddings().embed_query('test')
            self.assertNotIn('unit-test-placeholder',str(caught.exception))

    def test_key_cannot_be_sent_to_another_endpoint(self):
        with self.assertRaises(ValueError):
            OpenAIEmbeddings(model='text-embedding-3-small',base_url='https://other.invalid/v1',api_key='unit-test-placeholder')

    def test_optional_wording_has_no_tools_or_authorization_and_has_token_cap(self):
        payload={'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'Synthetic demo: investigation opened, reference ESC-002.'}]}],'usage':{'input_tokens':100,'output_tokens':12}}
        with patch('src.openai_integration.httpx.post',return_value=Mock(json=Mock(return_value=payload))) as post:
            result=response_draft('Synthetic demo: investigation opened, reference ESC-002.',environ={'OPENAI_API_KEY':'unit-test-placeholder','CHAT_MODEL':'gpt-6-luna'})
            self.assertEqual(result['status'],'draft')
            request=post.call_args.kwargs['json']
            self.assertEqual(request['max_output_tokens'],180)
            self.assertIs(request['store'],False)
            self.assertEqual(request['reasoning'],{'effort':'none'})
            self.assertNotIn('tools',request)
            self.assertEqual(request['model'],'gpt-6-luna')

    def test_generation_failure_returns_no_false_confirmation(self):
        with patch('src.openai_integration.httpx.post',side_effect=RuntimeError('upstream failed')):
            result=response_draft('verified message',environ={'OPENAI_API_KEY':'unit-test-placeholder'})
        self.assertEqual(result['status'],'unavailable')
        self.assertIsNone(result['text'])

    def test_existing_retriever_selects_openai_without_changing_policy_validation(self):
        from src.retrieval import PolicyRetriever
        factory=Mock()
        env={'OPENAI_API_KEY':'unit-test-placeholder',
             'POSTGRES_CONNECTION_STRING':'postgresql+psycopg://demo:demo@localhost/test',
             'PGVECTOR_COLLECTION':'test_only',
             'MODEL_ENDPOINT':'https://api.openai.com/v1',
             'EMBEDDING_MODEL':'openai:text-embedding-3-small'}
        retriever=PolicyRetriever.from_env(environ=env,vector_store_factory=factory)
        self.assertIsInstance(factory.call_args.kwargs['embeddings'],OpenAIEmbeddings)
        self.assertEqual(len(retriever.documents),9)
        self.assertFalse(any(doc.metadata['source_id']=='delivery_policy' and doc.metadata['version']==1 for doc in retriever.documents))

    def test_repeat_indexing_skips_api_calls_for_matching_passages(self):
        documents=load_policy_documents()
        persisted=[Document(id=doc.metadata['passage_id'],page_content=doc.page_content,metadata=doc.metadata) for doc in documents]
        store=Mock()
        store.get_by_ids.return_value=persisted
        store.embeddings=SimpleNamespace(calls=0,tokens=0)
        report=index_current_policies(SimpleNamespace(documents=documents,vector_store=store))
        self.assertEqual(report['indexed_now'],0)
        self.assertEqual(report['verified_current_passages'],9)
        store.add_documents.assert_not_called()

    def test_only_current_missing_passages_are_indexed(self):
        documents=load_policy_documents()
        persisted=[Document(id=doc.metadata['passage_id'],page_content=doc.page_content,metadata=doc.metadata) for doc in documents]
        store=Mock()
        store.get_by_ids.side_effect=[[],persisted]
        store.embeddings=SimpleNamespace(calls=1,tokens=1000)
        report=index_current_policies(SimpleNamespace(documents=documents,vector_store=store))
        self.assertEqual(report['indexed_now'],9)
        self.assertTrue(all(doc.metadata['current'] is True for doc in store.add_documents.call_args.kwargs['documents']))
        self.assertFalse(any(doc.metadata['source_id']=='delivery_policy' and doc.metadata['version']==1 for doc in documents))


if __name__ == '__main__':
    unittest.main()

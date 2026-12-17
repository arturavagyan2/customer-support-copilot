"""Regressions for newly added message rendering and safe CLI defaults."""

import unittest
from unittest.mock import patch

from src.cli import customer_message, parser, select_retriever


class CLITests(unittest.TestCase):
    def state(self, status='action_unconfirmed', succeeded=False, data=None):
        return {'final_result': {
            'order_id':'ORD-005', 'status':status, 'action_succeeded':succeeded,
            'simulated_services':True, 'tracking_errors':[],
            'decision_action':'escalate', 'action_outcome':{
                'status':'unconfirmed' if status=='action_unconfirmed' else 'confirmed',
                'error_kind':'timeout', 'data':data,
            },
        }}

    def test_timeout_message_never_claims_escalation_success(self):
        message = customer_message(self.state())
        self.assertIn('unconfirmed',message)
        self.assertIn('timed out',message)
        self.assertNotIn('was opened',message)
        self.assertIn('reconcile',message)

    def test_success_message_requires_valid_matching_confirmation(self):
        receipt={'success':True,'order_id':'ORD-005','action_type':'escalation','request_id':'ESC-005'}
        message = customer_message(self.state('action_confirmed',True,receipt))
        self.assertIn('was opened',message)
        self.assertIn('ESC-005',message)
        for changes in ({'success':False},{'order_id':'ORD-002'},{'action_type':'refund'},{'request_id':None}):
            with self.subTest(changes=changes):
                message = customer_message(self.state('action_confirmed',True,dict(receipt,**changes)))
                self.assertNotIn('was opened',message)
                self.assertIn('could not be validated',message)

    def test_failed_action_never_claims_success(self):
        state=self.state('action_failed')
        state['final_result']['action_outcome']['status']='tool_error'
        message=customer_message(state)
        self.assertIn('could not be confirmed',message)
        self.assertNotIn('was opened',message)

    def test_context_and_refund_history_are_never_implicitly_approved(self):
        args=parser().parse_args(['ORD-006','Refund this order.'])
        self.assertIs(args.refund_history_clear,False)
        self.assertIs(args.nonreceipt,False)
        args=parser().parse_args(['ORD-007','Not received.','--nonreceipt'])
        self.assertIs(args.nonreceipt,True)

    def test_auto_retrieval_does_not_silently_mock_partial_configuration(self):
        with patch('src.cli.dotenv_values',return_value={}), patch.dict('src.cli.os.environ',{'MODEL_ENDPOINT':'https://configured.invalid'},clear=True):
            retriever,mode=select_retriever('auto')
            self.assertIsNone(retriever)
            self.assertEqual(mode,'pgvector')
        with patch('src.cli.dotenv_values',return_value={}), patch.dict('src.cli.os.environ',{},clear=True):
            retriever,mode=select_retriever('auto')
            self.assertEqual(mode,'mock_vector_database')
            self.assertTrue(retriever.documents)


if __name__ == '__main__':
    unittest.main()

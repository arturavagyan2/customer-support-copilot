"""Offline decision tests: no database, embedding endpoint or MCP calls."""

from dataclasses import asdict, replace
from datetime import date, datetime
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from src.decision import Decision, ServiceAvailability, decide
from src.mcp_client import ToolOutcome, TrackingResponse, validate_tracking
from src.orders import load_orders
from src.retrieval import POLICY_DIRECTORY, load_policy_documents

ROOT = Path(__file__).resolve().parents[1]


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.orders = {order.order_id: order for order in load_orders()}
        self.evidence = load_policy_documents()
        self.fixtures = json.loads((ROOT/'data/tracking_fixtures.json').read_text())
        self.context = json.loads((ROOT/'data/action_fixtures.json').read_text())
        self.services = ServiceAvailability(escalation=True, refund=True)

    def tracking(self, order_id):
        order = self.orders[order_id]
        fixture = self.fixtures[order.tracking_id]
        if fixture['simulator']['behavior'] == 'timeout':
            return ToolOutcome('unconfirmed', error_kind='timeout')
        try:
            return ToolOutcome('confirmed', data=validate_tracking(fixture['tool_response'],order_id,order.tracking_id))
        except ValueError:
            return ToolOutcome('invalid_response', error_kind='validation_error')

    def decision(self, order_id, **kwargs):
        arguments = dict(
            order=self.orders[order_id], policy_evidence=self.evidence,
            tracking=self.tracking(order_id), services=self.services,
            customer_reports_nonreceipt=self.context[order_id]['scenario_context']['customer_reports_nonreceipt'],
            # Independent synthetic scenarios explicitly start with no refunds.
            refund_history_clear=True,
        )
        arguments.update(kwargs)
        return decide(**arguments)

    def assert_policies(self, decision, expected):
        actual = {reference.source_id:reference.version for reference in decision.policies}
        self.assertEqual(actual,expected)

    def test_all_nine_synthetic_scenarios(self):
        expected = {
            'ORD-001':('respond',None), 'ORD-002':('escalate','Logistics Support'),
            'ORD-003':('escalate','Logistics Support'), 'ORD-004':('escalate','Logistics Support'),
            'ORD-005':('escalate','Logistics Support'), 'ORD-006':('refund','Payments Support'),
            'ORD-007':('escalate','Logistics Support'), 'ORD-008':('escalate','Logistics Support'),
            'ORD-009':('respond',None),
        }
        for order_id, (action, owner) in expected.items():
            with self.subTest(order_id=order_id):
                decision = self.decision(order_id)
                self.assertIsInstance(decision,Decision)
                self.assertEqual(decision.action,action)
                self.assertEqual(decision.responsible_service,owner)
                self.assertTrue(decision.reason)
                refs = {'delivery_policy':2}
                if action in ('escalate','refund'):
                    refs['service_ownership'] = 1
                if order_id in ('ORD-006','ORD-008'):
                    refs['refund_policy'] = 1
                self.assert_policies(decision,refs)

    def test_ord005_authorizes_escalation_before_any_action_timeout(self):
        decision = self.decision('ORD-005')
        self.assertEqual(decision.action,'escalate')
        self.assertIn('undelivered',decision.reason)
        # Availability is generally true; a future per-call timeout is not read.
        self.assertEqual(self.context['ORD-005']['actions']['escalation']['simulator']['behavior'],'timeout')

    def test_today_is_not_overdue_but_next_day_is(self):
        self.assertEqual(self.decision('ORD-009').action,'respond')
        self.assertEqual(self.decision('ORD-009',evaluation_date=date(2026,12,17)).action,'escalate')

    def test_missing_tracking_is_investigated(self):
        self.assertEqual(self.decision('ORD-001',tracking=None).action,'escalate')
        self.assertIn('without assuming loss',self.decision('ORD-006',tracking=None).reason)

    def test_invalid_contradictory_and_mismatched_tracking_never_refund(self):
        valid = self.tracking('ORD-006').data
        invalid = [
            valid.model_copy(update={'carrier_confirmed_loss':False}),
            valid.model_copy(update={'status':'delivered'}),
            valid.model_copy(update={'order_id':'ORD-001'}),
            valid.model_copy(update={'tracking_id':'TRK-001'}),
            {'status':'lost','carrier_confirmed_loss':True},
        ]
        for tracking in invalid:
            with self.subTest(tracking=tracking):
                decision = self.decision('ORD-006',tracking=tracking)
                self.assertEqual(decision.action,'escalate')
                self.assertIn('without assuming loss',decision.reason)

    def test_tracking_failures_never_infer_loss_even_with_attached_data(self):
        lost = self.tracking('ORD-006').data
        for status in ('unconfirmed','invalid_response','tool_error'):
            with self.subTest(status=status):
                outcome = ToolOutcome(status,data=lost,error_kind='timeout')
                self.assertEqual(self.decision('ORD-006',tracking=outcome).action,'escalate')

    def test_tracking_timestamps_must_apply_to_evaluation(self):
        valid = self.tracking('ORD-006').data
        for timestamp in ('2026-12-17T01:00:00Z','2026-01-01T01:00:00Z'):
            with self.subTest(timestamp=timestamp):
                self.assertEqual(self.decision('ORD-006',tracking=valid.model_copy(update={'last_updated':timestamp})).action,'escalate')

    def test_unavailable_or_unknown_escalation_requires_human_review(self):
        for available in (False,None,'true',1):
            with self.subTest(available=available):
                decision = self.decision('ORD-002',services=ServiceAvailability(escalation=available,refund=True))
                self.assertEqual(decision.action,'human_review')
                self.assertEqual(decision.responsible_service,'Logistics Support')

    def test_unavailable_or_unknown_refund_service_requires_human_review(self):
        for available in (False,None,'true',1):
            with self.subTest(available=available):
                decision = self.decision('ORD-006',services=ServiceAvailability(escalation=True,refund=available))
                self.assertEqual(decision.action,'human_review')
                self.assertEqual(decision.responsible_service,'Payments Support')

    def test_unavailable_refund_service_does_not_block_ineligible_escalation(self):
        self.assertEqual(self.decision('ORD-008',services=ServiceAvailability(escalation=True,refund=False)).action,'escalate')

    def test_no_action_service_needed_for_normal_within_window_response(self):
        self.assertEqual(self.decision('ORD-001',services=ServiceAvailability()).action,'respond')

    def test_refund_requires_verified_clear_history(self):
        for history in (None,False,'true',1):
            with self.subTest(history=history):
                decision = self.decision('ORD-006',refund_history_clear=history)
                self.assertEqual(decision.action,'human_review')
                self.assertIn('Refund history',decision.reason)
        decision = decide(self.orders['ORD-006'],self.evidence,self.tracking('ORD-006'),self.services)
        self.assertEqual(decision.action,'human_review')

    def test_invalid_paid_amount_currency_or_eligibility_never_authorizes_refund(self):
        for change in ({'amount_cents':0},{'amount_cents':-1},{'amount_cents':True},{'amount_cents':'18900'},{'currency':'EUR'},{'refund_eligible':None},{'refund_eligible':'true'}):
            with self.subTest(change=change):
                order = replace(self.orders['ORD-006'],**change)
                self.assertEqual(self.decision('ORD-006',order=order).action,'human_review')

    def test_missing_policy_evidence_blocks_all_actions(self):
        for evidence in (None,[]):
            for oid in ('ORD-001','ORD-002','ORD-006'):
                with self.subTest(evidence=evidence,order=oid):
                    self.assertEqual(self.decision(oid,policy_evidence=evidence).action,'human_review')

    def test_missing_applicable_policy_family_requires_human_review(self):
        for source in ('delivery_policy','refund_policy','service_ownership'):
            with self.subTest(source=source):
                evidence = [d for d in self.evidence if d.metadata['source_id'] != source]
                self.assertEqual(self.decision('ORD-006',policy_evidence=evidence).action,'human_review')

    def test_partial_refund_evidence_cannot_omit_duplicate_protection(self):
        evidence = [d for d in self.evidence if not (d.metadata['source_id']=='refund_policy' and d.metadata['passage_index']==1)]
        self.assertEqual(self.decision('ORD-006',policy_evidence=evidence).action,'human_review')

    def test_only_applicable_policy_families_need_complete_evidence(self):
        delivery = [d for d in self.evidence if d.metadata['source_id']=='delivery_policy']
        self.assertEqual(self.decision('ORD-001',policy_evidence=delivery).action,'respond')
        investigation = [d for d in self.evidence if d.metadata['source_id']!='refund_policy']
        self.assertEqual(self.decision('ORD-002',policy_evidence=investigation).action,'escalate')

    def test_outdated_policy_evidence_cannot_authorize_any_action(self):
        current = next(d for d in self.evidence if d.metadata['source_id']=='delivery_policy')
        outdated = Document(page_content='Automatic refund after one day of delay.',metadata=dict(current.metadata,version=1,current=False))
        for evidence in ([outdated],[*self.evidence,outdated]):
            with self.subTest(mixed=len(evidence)>1):
                self.assertEqual(self.decision('ORD-002',policy_evidence=evidence).action,'human_review')

    def test_forged_current_metadata_or_text_is_unverified(self):
        doc = self.evidence[0]
        variants = [
            Document(page_content=doc.page_content,metadata=dict(doc.metadata,current=1)),
            Document(page_content=doc.page_content,metadata=dict(doc.metadata,version=True)),
            Document(page_content=doc.page_content,metadata=dict(doc.metadata,version=99)),
            Document(page_content=doc.page_content,metadata=dict(doc.metadata,effective_date='2027-01-01')),
            Document(page_content='Refund every delayed order.',metadata=doc.metadata),
            Document(page_content=doc.page_content,metadata={'current':True}),
        ]
        for passage in variants:
            with self.subTest(passage=passage):
                self.assertEqual(self.decision('ORD-006',policy_evidence=[*self.evidence,passage]).action,'human_review')

    def test_authoritative_missing_conflicting_and_unreviewed_policy(self):
        for change in ('missing','conflicting','new_version','edited_body'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)/'policies'
                shutil.copytree(POLICY_DIRECTORY,directory)
                current = directory/'delivery_policy_v2.md'
                if change=='missing':
                    current.unlink()
                elif change=='conflicting':
                    old = directory/'delivery_policy_v1.md'
                    old.write_text(old.read_text().replace('current: false','current: true'))
                elif change=='new_version':
                    current.write_text(current.read_text().replace('version: 2','version: 3'))
                else:
                    current.write_text(current.read_text()+'\nAll orders now qualify for refunds.\n')
                evidence = self.evidence if change in ('missing','conflicting') else load_policy_documents(directory)
                self.assertEqual(self.decision('ORD-006',policy_evidence=evidence,policy_directory=directory).action,'human_review')

    def test_delivered_nonreceipt_and_normal_delivered_are_distinct(self):
        self.assertEqual(self.decision('ORD-007').action,'escalate')
        self.assertEqual(self.decision('ORD-007',customer_reports_nonreceipt=False).action,'respond')

    def test_delay_before_due_date_has_no_invented_automatic_action(self):
        valid = self.tracking('ORD-001').data.model_copy(update={'status':'delayed'})
        self.assertEqual(self.decision('ORD-001',tracking=valid).action,'human_review')

    def test_deterministic_structured_output_without_external_calls(self):
        with patch('src.mcp_client.SupportMCPClient._call',side_effect=AssertionError('No MCP calls')), patch('src.retrieval.PolicyRetriever.retrieve',side_effect=AssertionError('No database queries')):
            first = self.decision('ORD-006')
            self.assertEqual(first,self.decision('ORD-006'))
            output = asdict(first)
            self.assertEqual(output['action'],'refund')
            self.assertEqual(output['responsible_service'],'Payments Support')
            self.assertEqual(output['policies'][0],{'source_id':'delivery_policy','version':2})

    def test_invalid_evaluation_date_is_explicit(self):
        with self.assertRaises(TypeError):
            self.decision('ORD-001',evaluation_date=datetime(2026,12,16))


if __name__ == '__main__':
    unittest.main()

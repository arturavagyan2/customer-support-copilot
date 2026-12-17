"""Small synthetic demonstration CLI over the existing LangGraph workflow.

Example: python -B -m src.cli ORD-002 "My delivery is late."
Local synthetic MCP services are always used. Auto retrieval uses configured
PGVector when present, otherwise an explicitly labeled mocked vector boundary.
"""

import argparse
import asyncio
from dataclasses import asdict
from datetime import date
import json
import os

from dotenv import dotenv_values

from .decision import ServiceAvailability
from .mcp_client import PROJECT_ROOT, connect_mcp, validate_action
from .retrieval import PolicyRetriever, load_policy_documents
from .workflow import build_workflow


def select_retriever(mode='auto'):
    values = {**dotenv_values(PROJECT_ROOT / '.env'), **os.environ}
    names = ('POSTGRES_CONNECTION_STRING', 'PGVECTOR_COLLECTION', 'MODEL_ENDPOINT', 'EMBEDDING_MODEL')
    configured = any(values.get(name) and '<' not in values[name] for name in names)
    if mode == 'pgvector' or (mode == 'auto' and configured):
        # The workflow initializes real retrieval and reports failures explicitly.
        # Even partial configuration is attempted, never silently replaced by mocks.
        return None, 'pgvector'
    from unittest.mock import Mock
    documents = load_policy_documents()
    store = Mock()
    def mock_search(query, k, filter):
        allowed = filter['$and'][2]['passage_id']['$in']
        return [doc for doc in documents if doc.metadata['passage_id'] in allowed][:k]
    store.similarity_search.side_effect = mock_search
    return PolicyRetriever(store), 'mock_vector_database'


def customer_message(state):
    """Deterministic wording; decision intent alone never establishes success."""
    result = state['final_result']
    prefix = 'Synthetic demo: ' if result['simulated_services'] else ''
    tracking_note = ''
    if result['tracking_errors']:
        tracking_note = ('Tracking could not be confirmed (timeout). ' if any(
            error['code'] == 'timeout' for error in result['tracking_errors']
        ) else 'The tracking response could not be validated. ')
        tracking_note += 'Loss has not been established from this failure. '
    outcome = result['action_outcome']
    if outcome is not None:
        if (result['status'] == 'action_confirmed' and result['action_succeeded'] is True
                and outcome['status'] == 'confirmed'):
            try:
                operation = 'refund' if result['decision_action'] == 'refund' else 'escalation'
                receipt = validate_action(outcome['data'], result['order_id'], operation)
            except (ValueError, TypeError):
                return prefix + tracking_note + 'The action confirmation could not be validated. Support review is required.'
            reference = receipt.request_id or receipt.confirmation_id
            if operation == 'refund':
                return prefix + tracking_note + f'Your refund request was confirmed by Payments Support (reference {reference}).'
            return prefix + tracking_note + f'A delivery investigation was opened with Logistics Support (reference {reference}).'
        if outcome['status'] == 'unconfirmed':
            event = 'timed out' if outcome['error_kind'] == 'timeout' else 'could not be confirmed'
            return prefix + tracking_note + f'The action request {event}. Its outcome is unconfirmed. Support must reconcile the request before retrying.'
        return prefix + tracking_note + 'The requested action could not be confirmed. Support must review the failure before retrying.'
    if result['status'] == 'invalid_order':
        return prefix + 'The order could not be verified. Please check the order ID; no action was taken.'
    if result['status'] != 'completed' or result['decision_action'] != 'respond':
        owner = result['responsible_service'] or 'A support agent'
        return prefix + tracking_note + f'{owner} needs to review this case before any further action.'
    tracking = result['tracking']
    order = state['order']
    if tracking and tracking['status'] == 'delivered':
        return prefix + 'The carrier reports that your order was delivered.'
    promised = order.promised_delivery_date.isoformat()
    if promised == result['evaluation_date']:
        return prefix + f'Your order is in transit. Delivery is due today ({promised}); the promised date has not passed.'
    return prefix + f'Your order is in transit. Its promised delivery date is {promised} and has not passed as of {result["evaluation_date"]}.'


def parser():
    cli = argparse.ArgumentParser(description='Synthetic support demo: real LangGraph + local MCP; retrieval mode is explicitly reported.')
    cli.add_argument('order_id')
    cli.add_argument('complaint', help='Customer complaint, quoted as one shell argument.')
    cli.add_argument('--nonreceipt', action='store_true', help='Explicitly confirm the customer reports nonreceipt; do not infer from tracking.')
    cli.add_argument('--refund-history-clear', action='store_true', help='Explicitly attest the independent synthetic scenario has no completed, pending or unconfirmed refund.')
    cli.add_argument('--retrieval', choices=('auto', 'mock', 'pgvector'), default='auto', help='Auto attempts any configured PGVector settings; otherwise clearly labeled mocks. Services remain synthetic.')
    cli.add_argument('--openai-response', action='store_true', help='Request one optional OpenAI wording draft after a verified successful result. Decisions remain deterministic.')
    return cli


async def run_demo(args):
    retriever, retrieval_mode = select_retriever(args.retrieval)
    async with connect_mcp(local=True) as client:
        # Keep handshake timeout unchanged; fixture timeouts send no response.
        client.timeout_seconds = 1.0
        calls = []
        actual_call = client.session.call_tool
        async def record_call(name, *positional, **kwargs):
            calls.append({'tool_name': name, 'arguments': dict(kwargs.get('arguments') or {})})
            return await actual_call(name, *positional, **kwargs)
        client.session.call_tool = record_call
        graph = build_workflow(retriever=retriever, mcp_client=client, policy_retrieval_mode=retrieval_mode)
        state = await graph.ainvoke({
            'order_id': args.order_id.strip(), 'customer_question': args.complaint.strip(),
            'services': ServiceAvailability(escalation=True, refund=True),
            'customer_reports_nonreceipt': args.nonreceipt,
            'refund_history_clear': True if args.refund_history_clear else None,
        })
        final = state['final_result']
        tracking_request = next((call for call in calls if call['tool_name'] == client.tool_names['tracking']), None)
        tracking = state['tracking_result']
        output = {
            'mode': {'services': 'synthetic_local_mcp', 'mcp_communication': 'real_stdio',
                     'policy_retrieval': retrieval_mode, 'evaluation_date': final['evaluation_date']},
            'customer_complaint': args.complaint,
            'customer_reports_nonreceipt': args.nonreceipt,
            'refund_history_clear': state['refund_history_clear'],
            'order': asdict(state['order']) if state['order'] else None,
            'overdue': final['overdue'],
            'retrieved_policies': [{'source_id': source, 'version': version} for source, version in sorted({
                (doc.metadata['source_id'], doc.metadata['version']) for doc in state['policy_evidence']
            })],
            'tracking': {'request': tracking_request, 'status': tracking.status if tracking else 'not_called',
                         'validated_response': final['tracking'], 'errors': final['tracking_errors']},
            'decision': asdict(state['decision']) if state['decision'] else None,
            'action': {'request': final['action_request'], 'outcome': final['action_outcome'],
                       'succeeded': final['action_succeeded']},
            'status': final['status'], 'customer_message': customer_message(state),
            'workflow_errors': final['errors'], 'execution_trace': final['trace'], 'tool_calls': calls,
        }
        if getattr(args, 'openai_response', False):
            if output['status'] in ('completed', 'action_confirmed'):
                from .openai_integration import response_draft
                output['openai_response_draft'] = await asyncio.to_thread(response_draft, output['customer_message'])
            else:
                output['openai_response_draft'] = {'status': 'skipped_unconfirmed_outcome', 'text': None}
        return output


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        output = asyncio.run(run_demo(args))
    except Exception:
        # Setup failures are never rendered as successful customer actions.
        print(json.dumps({'status': 'setup_failed', 'services': 'synthetic_local_mcp',
                          'customer_message': 'The demonstration could not initialize. No successful action is confirmed.'}, indent=2))
        return 3
    print(json.dumps(output, indent=2, default=lambda value: value.isoformat() if isinstance(value, date) else str(value)))
    return 0 if output['status'] in ('completed', 'action_confirmed') else 3


if __name__ == '__main__':
    raise SystemExit(main())

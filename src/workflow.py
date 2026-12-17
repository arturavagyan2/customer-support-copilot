"""Deterministic LangGraph orchestration. No LLM, automatic retries or UI.

Run `python -B -m src.workflow` for an explicitly synthetic demonstration using
real LangGraph and MCP stdio; only the vector database/embeddings are mocked.
"""

import asyncio
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from .decision import Decision, ServiceAvailability, decide
from .mcp_client import (
    ActionResponse, SupportMCPClient, TOOL_NAMES, ToolOutcome, TrackingResponse,
    connect_mcp, validate_action, validate_tracking,
)
from .orders import DEFAULT_ORDERS_PATH, EVALUATION_DATE, Order, is_overdue, load_orders
from .retrieval import POLICY_DIRECTORY, PolicyRetriever, REQUIRED_SOURCES


class WorkflowError(TypedDict):
    node: str
    code: str
    message: str


class ActionRequest(TypedDict):
    action: Literal['escalate', 'refund']
    tool_name: str
    arguments: dict[str, str | int]


class PolicyCitation(TypedDict):
    source_id: str
    version: int


class FinalResult(TypedDict):
    order_id: str
    evaluation_date: str
    status: Literal['invalid_order', 'human_review', 'completed', 'action_confirmed', 'action_unconfirmed', 'action_failed']
    decision_action: str | None
    reason: str
    responsible_service: str | None
    policy_citations: list[PolicyCitation]
    overdue: bool | None
    tracking: dict[str, Any] | None
    tracking_errors: list[WorkflowError]
    action_request: ActionRequest | None
    action_outcome: dict[str, Any] | None
    action_succeeded: bool
    errors: list[WorkflowError]
    trace: list[str]
    simulated_services: bool | None
    policy_retrieval_mode: str


class WorkflowInput(TypedDict, total=False):
    customer_question: str
    order_id: str
    services: ServiceAvailability
    customer_reports_nonreceipt: bool
    refund_history_clear: bool | None


class WorkflowState(WorkflowInput, total=False):
    evaluation_date: date
    order: Order | None
    overdue: bool | None
    policy_evidence: list[Document]
    tracking_result: ToolOutcome | None
    tracking_errors: list[WorkflowError]
    decision: Decision | None
    decision_reason: str | None
    action_request: ActionRequest | None
    action_outcome: ToolOutcome | None
    workflow_errors: list[WorkflowError]
    execution_trace: list[str]
    simulated_services: bool | None
    final_result: FinalResult | None


def _error(node: str, code: str, message: str) -> WorkflowError:
    return {'node': node, 'code': code, 'message': message}


def build_workflow(
    *, retriever: PolicyRetriever | None = None,
    mcp_client: SupportMCPClient | None = None,
    orders_path: str | Path = DEFAULT_ORDERS_PATH,
    policy_directory: str | Path = POLICY_DIRECTORY,
    evaluation_date: date = EVALUATION_DATE,
    local_mcp: bool = False,
    mcp_timeout_seconds: float = 5.0,
    policy_retrieval_mode: Literal['pgvector', 'mock_vector_database'] = 'pgvector',
):
    """Compile an async StateGraph; construction itself contacts no services.

    A caller-managed MCP session can be shared across nodes/runs. Otherwise each
    call uses connect_mcp(), with errors retained in the workflow result. Policy
    indexing is an explicit prerequisite for a real configured PGVector store.
    Only WorkflowInput fields are accepted; callers cannot inject a decision,
    validated order, policy evidence or prior action receipt through graph input.
    """
    if type(evaluation_date) is not date:
        raise TypeError('evaluation_date must be a calendar date')

    def inspect_order(state: WorkflowState):
        # Clear all internal state so a new invocation cannot reuse an old receipt.
        update = {
            'evaluation_date': evaluation_date, 'order': None, 'overdue': None,
            'policy_evidence': [], 'tracking_result': None, 'tracking_errors': [],
            'decision': None, 'decision_reason': None, 'action_request': None,
            'action_outcome': None, 'workflow_errors': [],
            'execution_trace': ['inspect_order'], 'final_result': None,
            'simulated_services': mcp_client.simulated_services if mcp_client else None,
            'services': state.get('services', ServiceAvailability()),
            'customer_reports_nonreceipt': state.get('customer_reports_nonreceipt', False),
            'refund_history_clear': state.get('refund_history_clear'),
        }
        if not all(isinstance(state.get(key), str) and state[key].strip() for key in ('order_id', 'customer_question')):
            update['workflow_errors'] = [_error('inspect_order', 'invalid_input', 'A nonempty order ID and customer question are required.')]
            return update
        try:
            orders = load_orders(orders_path)
            order = next((order for order in orders if order.order_id == state['order_id']), None)
            if order is None:
                update['workflow_errors'] = [_error('inspect_order', 'unknown_order', 'The requested order was not found; no tools were called.')]
            else:
                update.update(order=order, overdue=is_overdue(order, evaluation_date))
        except Exception:
            update['workflow_errors'] = [_error('inspect_order', 'order_load_failed', 'Order data could not be loaded and validated; no tools were called.')]
        return update

    async def retrieve_policies(state: WorkflowState):
        def retrieve_all():
            source = retriever if retriever is not None else PolicyRetriever.from_env(
                directory=policy_directory, evaluation_date=evaluation_date,
            )
            passages = []
            for source_id in sorted(REQUIRED_SOURCES):
                # Retrieve complete short policies, not just the top-four overall.
                count = sum(d.metadata['source_id'] == source_id for d in source.documents)
                passages.extend(source.retrieve(state['customer_question'], source_id=source_id, k=max(count, 1)))
            return passages
        update = {'execution_trace': state['execution_trace'] + ['retrieve_policies']}
        try:
            update['policy_evidence'] = await asyncio.to_thread(retrieve_all)
        except Exception:
            update.update(policy_evidence=[], workflow_errors=state['workflow_errors'] + [
                _error('retrieve_policies', 'policy_retrieval_failed', 'Current policy evidence could not be retrieved or verified; human review is required.'),
            ])
        return update

    async def call_tool(method_name, arguments):
        if mcp_client is not None:
            return await getattr(mcp_client, method_name)(**arguments), mcp_client.simulated_services
        async with connect_mcp(local=local_mcp, timeout_seconds=mcp_timeout_seconds) as client:
            return await getattr(client, method_name)(**arguments), client.simulated_services

    async def check_tracking(state: WorkflowState):
        order = state['order']
        simulated = state['simulated_services']
        try:
            outcome, simulated = await call_tool('get_tracking', {'order_id': order.order_id, 'tracking_id': order.tracking_id})
            if not isinstance(outcome, ToolOutcome):
                raise ValueError('Missing typed tracking outcome')
            if outcome.status == 'confirmed':
                if not isinstance(outcome.data, TrackingResponse):
                    raise ValueError('Missing validated tracking response')
                validated = validate_tracking(outcome.data.model_dump(), order.order_id, order.tracking_id)
                outcome = ToolOutcome('confirmed', data=validated)
        except ValueError:
            outcome = ToolOutcome('invalid_response', error_kind='validation_error', message='Tracking response failed workflow validation.')
        except Exception:
            outcome = ToolOutcome('unconfirmed', error_kind='mcp_unavailable', message='Tracking dependency failed; no carrier result was confirmed.')
        errors = [] if outcome.status == 'confirmed' else [
            _error('check_tracking', outcome.error_kind or outcome.status, outcome.message or 'Tracking is missing, invalid or unconfirmed; loss is not established.'),
        ]
        return {
            'tracking_result': outcome, 'tracking_errors': errors,
            'simulated_services': simulated,
            'workflow_errors': state['workflow_errors'] + errors,
            'execution_trace': state['execution_trace'] + ['check_tracking'],
        }

    def current_decision(state):
        return decide(
            state['order'], state['policy_evidence'], state['tracking_result'], state['services'],
            customer_reports_nonreceipt=state['customer_reports_nonreceipt'],
            refund_history_clear=state['refund_history_clear'],
            evaluation_date=evaluation_date, policy_directory=policy_directory,
        )

    def make_decision(state: WorkflowState):
        errors = state['workflow_errors']
        try:
            decision = current_decision(state)
        except Exception:
            decision = Decision('human_review', 'The decision dependency failed; no action is authorized.')
            errors = errors + [_error('make_decision', 'decision_failed', decision.reason)]
        return {'decision': decision, 'decision_reason': decision.reason, 'workflow_errors': errors,
                'execution_trace': state['execution_trace'] + ['make_decision']}

    async def execute_action(state: WorkflowState):
        update = {'execution_trace': state['execution_trace'] + ['execute_action']}
        try:
            refreshed = current_decision(state)
        except Exception:
            refreshed = Decision('human_review', 'Action authorization could not be reverified; no action was sent.')
        # The deterministic engine is the sole authority. Policy edits or changed
        # inputs between nodes cannot reuse an earlier authorization.
        if refreshed != state['decision'] or refreshed.action not in ('refund', 'escalate'):
            update.update(decision=refreshed, decision_reason=refreshed.reason, workflow_errors=state['workflow_errors'] + [
                _error('execute_action', 'authorization_changed', 'Action authorization changed or could not be reverified; no action was sent.'),
            ])
            return update
        if state['action_request'] is not None:
            update.update(action_outcome=ToolOutcome('unconfirmed', error_kind='already_attempted', message='A prior action attempt requires reconciliation; no retry was sent.'))
            return update
        order = state['order']
        if refreshed.action == 'refund':
            operation, method = 'refund', 'request_refund'
            arguments = {'order_id': order.order_id, 'amount_cents': order.amount_cents, 'currency': order.currency}
        else:
            operation, method = 'escalation', 'request_escalation'
            arguments = {'order_id': order.order_id, 'reason': refreshed.reason}
        names = mcp_client.tool_names if mcp_client else TOOL_NAMES
        request: ActionRequest = {'action': refreshed.action, 'tool_name': names[operation], 'arguments': arguments}
        simulated = state['simulated_services']
        try:
            outcome, simulated = await call_tool(method, arguments)
            if not isinstance(outcome, ToolOutcome):
                raise ValueError('Missing typed action outcome')
            if outcome.status == 'confirmed':
                if not isinstance(outcome.data, ActionResponse):
                    raise ValueError('Missing validated action confirmation')
                validated = validate_action(outcome.data.model_dump(), order.order_id, operation)
                outcome = ToolOutcome('confirmed', data=validated)
        except ValueError:
            outcome = ToolOutcome('invalid_response', error_kind='validation_error', message='Action response failed workflow validation; success is not confirmed.')
        except Exception:
            outcome = ToolOutcome('unconfirmed', error_kind='action_dependency_failed', message='Action dependency failed; execution is unconfirmed. Reconcile before retrying.')
        errors = [] if outcome.status == 'confirmed' else [
            _error('execute_action', outcome.error_kind or outcome.status, outcome.message or 'Action was not confirmed; no retry was sent.'),
        ]
        update.update(action_request=request, action_outcome=outcome, simulated_services=simulated,
                      workflow_errors=state['workflow_errors'] + errors)
        return update

    def finalize(state: WorkflowState):
        decision, outcome = state['decision'], state['action_outcome']
        if state['order'] is None:
            status = 'invalid_order'
        elif outcome is not None:
            status = ('action_confirmed' if outcome.status == 'confirmed' else
                      'action_unconfirmed' if outcome.status == 'unconfirmed' else 'action_failed')
        elif decision is None or decision.action != 'respond':
            status = 'human_review'
        else:
            status = 'completed'
        trace = state['execution_trace'] + ['finalize']
        tracking = state['tracking_result']
        tracking_data = tracking.data.model_dump(mode='json') if tracking and tracking.status == 'confirmed' and isinstance(tracking.data, TrackingResponse) else None
        action_data = outcome.data.model_dump(mode='json') if outcome and outcome.status == 'confirmed' and isinstance(outcome.data, ActionResponse) else None
        result: FinalResult = {
            'order_id': state.get('order_id', '') if isinstance(state.get('order_id', ''), str) else '',
            'evaluation_date': evaluation_date.isoformat(),
            'status': status, 'decision_action': decision.action if decision else None,
            'reason': decision.reason if decision else state['workflow_errors'][0]['message'],
            'responsible_service': decision.responsible_service if decision else None,
            'policy_citations': [asdict(reference) for reference in decision.policies] if decision else [],
            'overdue': state['overdue'], 'tracking': tracking_data,
            'tracking_errors': state['tracking_errors'], 'action_request': state['action_request'],
            'action_outcome': {'status': outcome.status, 'data': action_data, 'error_kind': outcome.error_kind, 'message': outcome.message} if outcome else None,
            'action_succeeded': status == 'action_confirmed',
            'errors': state['workflow_errors'], 'trace': trace,
            'simulated_services': state['simulated_services'], 'policy_retrieval_mode': policy_retrieval_mode,
        }
        return {'final_result': result, 'execution_trace': trace}

    graph = StateGraph(WorkflowState, input_schema=WorkflowInput)
    for name, node in (
        ('inspect_order', inspect_order), ('retrieve_policies', retrieve_policies),
        ('check_tracking', check_tracking), ('make_decision', make_decision),
        ('execute_action', execute_action), ('finalize', finalize),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, 'inspect_order')
    graph.add_conditional_edges('inspect_order', lambda s: 'valid' if s['order'] is not None else 'invalid',
                                {'valid': 'retrieve_policies', 'invalid': 'finalize'})
    graph.add_conditional_edges('retrieve_policies', lambda s: 'ready' if s['policy_evidence'] else 'failed',
                                {'ready': 'check_tracking', 'failed': 'make_decision'})
    graph.add_edge('check_tracking', 'make_decision')
    graph.add_conditional_edges('make_decision', lambda s: s['decision'].action,
                                {'respond': 'finalize', 'human_review': 'finalize',
                                 'escalate': 'execute_action', 'refund': 'execute_action'})
    graph.add_edge('execute_action', 'finalize')
    graph.add_edge('finalize', END)
    # Deliberately no retry policy, checkpoint/resume loop or action retry edges.
    return graph.compile()


async def _demo():
    # Explicit demo only: mock the unavailable vector database/embedding boundary,
    # retaining the real policy loader, retriever validation, graph and MCP SDK.
    from unittest.mock import Mock
    from .retrieval import load_policy_documents
    documents = load_policy_documents()
    store = Mock()
    def mock_search(query, k, filter):
        allowed = filter['$and'][2]['passage_id']['$in']
        return [doc for doc in documents if doc.metadata['passage_id'] in allowed][:k]
    store.similarity_search.side_effect = mock_search
    retriever = PolicyRetriever(store)
    async with connect_mcp(local=True) as client:
        client.timeout_seconds = 0.1
        graph = build_workflow(retriever=retriever, mcp_client=client, policy_retrieval_mode='mock_vector_database')
        results = []
        for order_id in ('ORD-002', 'ORD-005'):
            state = await graph.ainvoke({
                'customer_question': 'Please investigate my delayed delivery.', 'order_id': order_id,
                'services': ServiceAvailability(escalation=True, refund=True),
                # No refund clearance is needed or inferred for these escalations.
            })
            results.append(state['final_result'])
        print(json.dumps({'demo': 'Real LangGraph + MCP; synthetic business services; mocked vector database/embeddings', 'results': results}, indent=2))


if __name__ == '__main__':
    asyncio.run(_demo())

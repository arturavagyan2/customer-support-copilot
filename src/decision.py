"""Offline, deterministic decisions for the reviewed synthetic policy revisions.

No retrieval queries, MCP calls, actions or customer messages are executed here.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document

from .mcp_client import ToolOutcome, TrackingResponse, validate_tracking
from .orders import EVALUATION_DATE, Order, is_overdue
from .retrieval import POLICY_DIRECTORY, PolicyError, load_policy_documents

# Reviewed policy bodies supporting these coded rules. New revisions OR content
# changes require rule review; a newly marked current file cannot authorize money.
# Digests use the ordered passage contents emitted by load_policy_documents().
REVIEWED_POLICIES = {
    'delivery_policy': (2, '6f77aa9b1323071c52a9307124cdf9d7576b54070bde9d959621da6bb56d454f'),
    'refund_policy': (1, 'be1173907e0c2325273c973982beeb30c2a7ba3e49f2b5a0b0a75887580a541d'),
    'service_ownership': (1, '220ad4d35a91d1cca04efabdb3e1c15636d344ea1a8b614febd8f9478474fe21'),
}


@dataclass(frozen=True)
class PolicyReference:
    source_id: str
    version: int


@dataclass(frozen=True)
class ServiceAvailability:
    # Unknown is unavailable for authorization. No availability probes occur.
    escalation: bool | None = None
    refund: bool | None = None


@dataclass(frozen=True)
class Decision:
    action: Literal['respond', 'escalate', 'refund', 'human_review']
    reason: str
    policies: tuple[PolicyReference, ...] = ()
    responsible_service: str | None = None


def _verified_evidence(evidence, directory, evaluation_date) -> set[str]:
    """Verify evidence against authority, not just its claimed current flag.

    Require complete passage coverage for every policy family used in a decision.
    Policies are short; partial evidence must not omit a restriction such as
    duplicate-refund prevention. This performs local file reads only.
    """
    authoritative = load_policy_documents(directory, evaluation_date)
    if {doc.metadata['source_id'] for doc in authoritative} != set(REVIEWED_POLICIES):
        raise PolicyError('Unreviewed policy family in authoritative corpus')
    for source, (version, digest) in REVIEWED_POLICIES.items():
        passages = [d for d in authoritative if d.metadata['source_id'] == source]
        actual = hashlib.sha256(json.dumps([d.page_content for d in passages]).encode()).hexdigest()
        if any(d.metadata['version'] != version for d in passages) or actual != digest:
            raise PolicyError(f'Current {source} has not been reviewed for these decision rules')
    if not evidence:
        raise PolicyError('Missing retrieved policy evidence')
    allowed = {d.metadata['passage_id']: d for d in authoritative}
    verified_ids = set()
    for passage in evidence:
        if not isinstance(passage, Document):
            raise PolicyError('Unverified retrieved policy evidence')
        metadata = passage.metadata
        if type(metadata.get('version')) is not int or metadata.get('current') is not True:
            raise PolicyError('Outdated or invalid retrieved policy metadata')
        expected = allowed.get(metadata.get('passage_id'))
        if expected is None or metadata != expected.metadata or passage.page_content != expected.page_content:
            raise PolicyError('Retrieved policy evidence does not match authoritative current passages')
        verified_ids.add(metadata['passage_id'])
    return {
        source for source in REVIEWED_POLICIES
        if {d.metadata['passage_id'] for d in authoritative if d.metadata['source_id'] == source} <= verified_ids
    }


def decide(
    order: Order,
    policy_evidence: Sequence[Document] | None,
    tracking: TrackingResponse | ToolOutcome | None,
    services: ServiceAvailability,
    *,
    customer_reports_nonreceipt: bool = False,
    refund_history_clear: bool | None = None,
    evaluation_date: date = EVALUATION_DATE,
    policy_directory: str | Path = POLICY_DIRECTORY,
) -> Decision:
    """Choose a proposed action without executing it.

    refund_history_clear=True is an explicit caller attestation that completed,
    pending and unconfirmed refunds have been checked and none exists. It is
    never inferred from eligibility, an available service or a missing response.
    Retrieved passages must cover each applicable policy family in full; callers
    may combine retrieval results from multiple source-specific searches.
    """
    if type(evaluation_date) is not date:
        raise TypeError('evaluation_date must be a calendar date')
    try:
        verified_sources = _verified_evidence(policy_evidence, policy_directory, evaluation_date)
    except (PolicyError, OSError, ValueError, TypeError):
        return Decision('human_review', 'Current policy evidence is missing, conflicting, outdated or unverified; no action is authorized.')

    def result(action, reason, sources, owner=None):
        if not set(sources) <= verified_sources:
            return Decision('human_review', 'Incomplete applicable policy evidence; no action is authorized.')
        references = tuple(PolicyReference(source, REVIEWED_POLICIES[source][0]) for source in sorted(sources))
        if action in ('escalate', 'refund'):
            available = (services.escalation if action == 'escalate' else services.refund) if isinstance(services, ServiceAvailability) else None
            if available is not True:
                return Decision('human_review', f'{owner} action service is unavailable or unverified; no action is authorized.', references, owner)
        return Decision(action, reason, references, owner)

    delivery = {'delivery_policy'}
    investigation = delivery | {'service_ownership'}
    loss_policies = investigation | {'refund_policy'}
    if not isinstance(order, Order) or not all(
        isinstance(value, str) and value.strip()
        for value in (order.order_id, order.customer_id, order.product_name, order.tracking_id)
    ):
        return result('human_review', 'Order identifiers or order information are unverified.', delivery)
    if (
        type(order.order_date) is not date or type(order.promised_delivery_date) is not date
        or order.order_date > order.promised_delivery_date or order.order_date > evaluation_date
        or type(order.amount_cents) is not int or order.amount_cents <= 0
        or order.currency != 'USD' or type(order.refund_eligible) is not bool
    ):
        return result('human_review', 'Order dates, paid amount, currency or refund eligibility are invalid or unverified.', delivery)
    if type(customer_reports_nonreceipt) is not bool:
        return result('human_review', 'Customer nonreceipt context is unverified.', delivery)

    if isinstance(tracking, ToolOutcome):
        if tracking.status != 'confirmed':
            reason = 'Tracking API failed or returned unconfirmed/invalid data; investigate without assuming loss.'
            return result('escalate', reason, investigation, 'Logistics Support')
        tracking = tracking.data
    if not isinstance(tracking, TrackingResponse):
        return result('escalate', 'Missing or invalid tracking; investigate without assuming loss.', investigation, 'Logistics Support')
    try:
        # Revalidate: typed models can be mutated or copied without validation.
        tracking = validate_tracking(tracking.model_dump(), order.order_id, order.tracking_id)
        updated = datetime.fromisoformat(tracking.last_updated.replace('Z', '+00:00')).astimezone(timezone.utc).date()
        if updated > evaluation_date or updated < order.order_date:
            raise ValueError('Tracking timestamp is outside the evaluation period')
    except (ValueError, TypeError):
        return result('escalate', 'Invalid, contradictory or mismatched tracking; investigate without assuming loss.', investigation, 'Logistics Support')

    if customer_reports_nonreceipt and tracking.status == 'delivered':
        return result('escalate', 'Carrier delivery conflicts with customer nonreceipt; investigate without assuming loss.', investigation, 'Logistics Support')
    if tracking.carrier_confirmed_loss:
        if not order.refund_eligible:
            return result('escalate', 'Carrier-confirmed loss but order is refund ineligible; investigate without refund.', loss_policies, 'Logistics Support')
        if refund_history_clear is not True:
            return result('human_review', 'Refund history is not verified clear; reconcile completed, pending or unconfirmed refunds before authorizing another.', loss_policies, 'Payments Support')
        return result('refund', 'Carrier-confirmed loss with eligible order, valid paid amount and verified clear refund history.', loss_policies, 'Payments Support')
    if is_overdue(order, evaluation_date) and tracking.status != 'delivered':
        return result('escalate', 'Promised delivery date has passed and shipment is undelivered; investigate.', investigation, 'Logistics Support')
    if tracking.status == 'delayed':
        return result('human_review', 'Delayed tracking before the promised date has passed has no automatic action rule in the reviewed policies.', investigation, 'Logistics Support')
    return result('respond', 'Normal tracking within the delivery window or completed delivery without a nonreceipt dispute.', delivery)

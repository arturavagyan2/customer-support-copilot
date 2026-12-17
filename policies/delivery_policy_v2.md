---
source_id: delivery_policy
version: 2
effective_date: 2026-12-01
current: true
---
# Delivery policy v2 — current synthetic policy

An order is overdue only when the evaluation date is strictly later than its
promised delivery date. A promised delivery date of today has not passed.
Use calendar dates in UTC for this synthetic evaluation.

Overdue, undelivered shipments require a Logistics Support investigation.
Missing, invalid or contradictory tracking requires investigation; never infer
loss from absent status, delay, a timeout, or a delivered/nonreceipt dispute.
A carrier-delivered shipment disputed by the customer requires investigation.
Report tracking failures accurately and request investigation when available.

Carrier-confirmed loss must be evaluated under the current refund policy.
For a confirmed loss that qualifies for refund, a successful refund is the
expected terminal action; no separate investigation is required. If a refund
is not permitted or cannot be confirmed, escalate or request human review.
No proactive action is required for valid in-transit shipments whose promised
delivery date has not passed.

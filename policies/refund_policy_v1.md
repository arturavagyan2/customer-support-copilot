---
source_id: refund_policy
version: 1
effective_date: 2026-12-01
current: true
---
# Refund policy v1 — current synthetic policy

A full refund is permitted only if the carrier explicitly confirms loss, the
order is refund eligible, its paid amount is a positive integer number of USD
cents, and the refund service is available. Eligibility alone is insufficient.
Refund the recorded paid amount once, using the order currency.

Before any refund, check existing refund records and pending or unconfirmed
requests. Avoid duplicate refunds. A timeout does not prove rejection: reconcile
the original request before retrying, preserving a stable idempotency key when
supported. A successful completed refund fixture represents one completed refund.

For ineligibility, invalid payment data, unavailable services or unresolved
status, escalate to Logistics Support for delivery investigation and/or request
Payments Support human review for refund issues. Never claim an unconfirmed
refund succeeded, and never use delay alone as refund authorization.

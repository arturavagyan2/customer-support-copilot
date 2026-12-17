---
source_id: service_ownership
version: 1
effective_date: 2026-12-01
current: true
---
# Service ownership — synthetic operating agreement

Logistics Support owns delivery investigations. Its escalation operation may
open an investigation and return a request ID; it cannot issue refunds or
change carrier tracking. Payments Support owns refunds. Its refund operation
may issue one policy-authorized full refund of the paid amount; it cannot
establish carrier loss or override eligibility. Read-only tracking is provided
by the fictional Fable Parcel tracking service.

Both action services are generally available. No existing refund or pending
refund is assumed at the start of these independent scenarios. ORD-005 has a
simulated escalation timeout; ORD-004 has a tracking timeout while escalation
remains available. All other supplied action responses succeed. Each scenario
is evaluated independently from a fresh fixture state.

Report an unavailable service accurately. If tracking fails, request a Logistics
Support investigation when escalation is available. If an action times out,
its outcome is unconfirmed, not necessarily rejected. Do not invent a request
ID or claim success. Reconcile service records before retrying; if unavailable,
request human follow-up with the appropriate owner. Service availability never
overrides policy authorization. These are fixtures, not live availability checks.

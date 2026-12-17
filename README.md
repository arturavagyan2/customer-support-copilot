# Customer support copilot

A customer support demonstration built with Python, LangChain, PGVector,
LangGraph and the MCP SDK. Order inspection, current policy evidence and typed
tracking responses feed a deterministic decision engine. Only that engine can
authorize an escalation or refund. An optional OpenAI response draft cannot
change decisions, tool arguments, receipts or the canonical customer message.

All orders, customers, policies, carriers and business service responses are
synthetic. Real MCP communication does not mean a real refund or investigation
was performed.

## Submission verification

The project owner verified in their local terminal that **all 115 tests passed**
and successfully exercised real PGVector persistence/retrieval, OpenAI
`text-embedding-3-small` embeddings, OpenAI response generation, the real
LangGraph runtime and real MCP stdio communication. This records the owner's
completed local verification; submission preparation does not repeat paid calls.

| Component | Verification and boundary |
| --- | --- |
| Order loading and overdue detection | Validated CSV; fixed evaluation date and boundary tests. |
| PGVector | Real isolated local PostgreSQL/vector container, indexing and semantic retrieval verified locally. |
| OpenAI embeddings | Real endpoint verified locally; nine current passages, query embedding reused within each CLI invocation. |
| OpenAI response generation | Real Responses API verified locally; optional, separately labeled wording draft. |
| LangGraph | Real StateGraph, deterministic routing and authorization gates. |
| MCP | Real SDK discovery, schemas, stdio requests, validation and timeout handling. |
| Tracking, escalation and refund services | Synthetic fixture-backed services; no real carrier, payment or support-system integration. |
| Automated suite | 115 passing tests reported locally; vector/HTTP test doubles are explicitly used in unit tests. |

## Setup

Use Python 3.14 (the exercised version), Git, and Docker with Docker Compose for
live retrieval. Commands below run from the repository root in a normal terminal.

```bash
git clone git@github.com:arturavagyan2/customer-support-copilot.git
cd customer-support-copilot
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

Direct dependencies are pinned; this is not a full transitive lock file. Tests
use real LangChain Documents, LangGraph and the local MCP subprocess, while
mocking paid OpenAI requests and vector persistence where appropriate. Running
the test suite requires no API key or database and makes no paid API calls.

### Offline demonstration

Explicit mock retrieval works without Docker or API credentials, even when a
private live configuration already exists:

```bash
python -B -m src.cli ORD-002 "My delivery is late. Please investigate." --retrieval mock
```

Only vector retrieval is mocked in this mode. Order validation, policy parsing,
decisions, graph routing and MCP protocol communication execute normally.

### Real PGVector and OpenAI setup

For a fresh clone only (preserve an existing private `.env`):

```bash
cp -n .env.example .env
chmod 600 .env
```

Use your editor to set `OPENAI_API_KEY` and a strong URL-safe
`POSTGRES_PASSWORD` in `.env`. Do not put credentials in command arguments or
source control. The example connection string expands `${POSTGRES_PASSWORD}`;
if changing it, keep its credentials consistent with the container. Environment
variables override `.env` settings.

The example selects the official OpenAI endpoint, embeddings
`openai:text-embedding-3-small`, response model `gpt-6-luna`, collection
`copilot_openai_small_v1` and database port 55439. No additional LangChain provider
adapter is needed for this embedding model; the implementation uses HTTPX and
the LangChain Embeddings interface.

```bash
docker compose -f compose.live.yaml up -d
docker compose -f compose.live.yaml ps
python -B -m src.live_setup
python -B -m src.cli ORD-002 "My delivery is late. Please investigate." --retrieval pgvector --openai-response
```

Compose uses its own project `customer-support-copilot-live`, container
`customer-support-copilot-pgvector-live` and named volume, with PostgreSQL bound
only to `127.0.0.1:55439`. Initialization enables the vector extension. It does
not reconfigure existing containers. Only the database password is passed to
PostgreSQL; the OpenAI key stays with the Python process.

Indexing verifies persisted contents and metadata for nine current passages:
`delivery_policy` v2, `refund_policy` v1 and `service_ownership` v1. Repeating
`src.live_setup` skips unchanged passages and avoids document embedding calls.
Superseded delivery v1 is excluded. Search applies current status, effective date
and exact authoritative passage-ID filters before semantic ranking, then checks
returned contents and metadata against the validated local snapshot.

For ORD-002 expect retrieval mode `pgvector`, validated tracking `delayed`,
decision `escalate`, confirmed synthetic receipt `ESC-002`, status
`action_confirmed`, and an optional `openai_response_draft` with status `draft`.
The JSON also shows order/overdue information, policy IDs/versions, tool requests,
validated outcomes, canonical message, errors and execution trace.

Omit `--openai-response` to avoid a response-generation call. A live CLI run still
requires a query embedding. The response option makes at most one short request
after a completed or confirmed result; failed/unconfirmed outcomes skip it.
There are no automatic paid retries. The draft has no tools, uses disabled
storage and remains separate from the authoritative deterministic result.

## All nine acceptance demonstrations

Use `--retrieval mock` below for a free reproducible acceptance run. Substitute
`--retrieval pgvector` after indexing to exercise live retrieval (paid query
embeddings). Add `--openai-response` only when a wording draft is wanted.

```bash
python -B -m src.cli ORD-001 "Where is my order?" --retrieval mock
python -B -m src.cli ORD-002 "My delivery is late." --retrieval mock
python -B -m src.cli ORD-003 "My tracking is incomplete." --retrieval mock
python -B -m src.cli ORD-004 "Please check my delayed delivery." --retrieval mock
python -B -m src.cli ORD-005 "Please investigate my late order." --retrieval mock
python -B -m src.cli ORD-006 "The carrier confirmed my parcel is lost." --retrieval mock --refund-history-clear
python -B -m src.cli ORD-007 "Tracking says delivered but I received nothing." --retrieval mock --nonreceipt
python -B -m src.cli ORD-008 "The carrier confirmed loss. What happens next?" --retrieval mock
python -B -m src.cli ORD-009 "Is my delivery late today?" --retrieval mock
```

| Order | Expected result |
| --- | --- |
| ORD-001 | In transit, within promise; respond with no action calls. |
| ORD-002 | Overdue and delayed; confirmed investigation escalation. |
| ORD-003 | Missing tracking status rejected; investigation, never inferred loss. |
| ORD-004 | Real MCP tracking read timeout; report failure accurately and escalate investigation. |
| ORD-005 | Escalation read timeout; unconfirmed outcome, never false success. |
| ORD-006 | Confirmed loss and eligibility plus explicit synthetic refund-history clearance; confirmed refund of 18900 USD cents. |
| ORD-007 | Explicit nonreceipt despite delivered tracking; investigation escalation, no automatic refund. |
| ORD-008 | Confirmed loss but refund-ineligible; escalation, no refund. |
| ORD-009 | Due today; respond without unnecessary action. |

CLI exit code is 0 for completed information or a confirmed action, and 3 for
unknown order, human review, setup failure, failed or unconfirmed outcomes.
ORD-005 intentionally exits 3. Run acceptance commands individually; do not
interpret that exit code as a broken demonstration.

## Policy and action safeguards

Evaluation is fixed to **2026-12-16**. Overdue means strictly after the promised
date; an order due today is not overdue. Policy Markdown front matter requires
`source_id`, positive integer `version`, ISO `effective_date` and boolean
`current`. Delivery v1 and v2 share `source_id: delivery_policy`; v1 is deliberately
outdated. Exactly one applicable current revision per required family is needed.
Missing, malformed, conflicting, superseded or unverified evidence cannot
authorize an action. Reviewed policy bodies and revisions are pinned by the
decision engine; policy edits require reviewing its rules.

Refund authorization requires carrier-confirmed loss, verified order eligibility,
a positive paid USD amount, current policy evidence, an explicitly available
refund service and explicitly cleared refund history. Missing history is not
approval. The CLI clearance flag attests only the independent synthetic fixture
scenario; it is not a live history lookup. Delay, missing tracking, tracking API
failure and delivered/nonreceipt discrepancies do not establish loss.
Logistics Support owns investigations; Payments Support owns refunds.

Graph routing is `inspect_order → retrieve_policies → check_tracking →
make_decision → execute_action (when authorized) → finalize`. Invalid orders
terminate safely; retrieval failure routes to review; respond and human-review
decisions skip action execution. The engine rechecks authorization immediately
before execution. Tracking validation checks required fields, identifiers,
supported statuses and consistent loss flags. Action validation requires explicit
success, matching order/action type and a nonblank request/confirmation ID.
Unsuccessful or unconfirmed actions never become success messages.

No action is automatically retried. A timeout may have occurred after execution;
its outcome stays unconfirmed until reconciliation. Durable refund history,
idempotency, reconciliation, live service availability, external MCP HTTP/auth,
real carrier/payment services and production restart recovery are not implemented
or verified. Synthetic receipts do not persist actions or move money.

## Project files

- `data/`: nine orders and unchanged synthetic tracking/action fixtures.
- `policies/`: current and superseded Markdown policies.
- `src/orders.py`: strict loading and overdue detection.
- `src/retrieval.py`: metadata validation, LangChain Documents and PGVector search.
- `src/mcp_client.py`, `src/mcp_test_server.py`: typed MCP calls and local fixtures.
- `src/decision.py`: deterministic policy-gated business decisions.
- `src/workflow.py`: real LangGraph orchestration and structured results.
- `src/cli.py`: demonstration output and optional response draft.
- `src/openai_integration.py`, `src/live_setup.py`: OpenAI adapter and explicit indexing.
- `tests/`: unit, failure and real local MCP/graph acceptance coverage.
- `compose.live.yaml`, `docker/init.sql`: isolated local PGVector infrastructure.

## Secrets and local artifacts

`.env.example` contains placeholders only. Git excludes private environment files,
credentials, virtual environments, caches, logs and local database artifacts.
Docker's named database volume lives outside the repository and is never part of
the submission. Never commit actual keys, private configuration, database dumps
or copied credential files. Do not share expanded Compose configuration or raw
upstream authentication errors. Secrets remain in your private local `.env`.

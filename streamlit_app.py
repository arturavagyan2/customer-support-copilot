"""Interactive fixture demonstration of the existing Copilot CLI."""
from pathlib import Path
import json
import subprocess
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent

SCENARIOS = {
    "ORD-001": ("Within delivery window", "Where is my order?", ()),
    "ORD-002": ("Overdue delivery", "My delivery is late. Please investigate.", ()),
    "ORD-003": ("Incomplete tracking", "My tracking is incomplete.", ()),
    "ORD-004": ("Tracking timeout", "Please check my delayed delivery.", ()),
    "ORD-005": ("Escalation timeout", "Please investigate my late order.", ()),
    "ORD-006": ("Eligible confirmed loss", "The carrier confirmed my parcel is lost.", ("--refund-history-clear",)),
    "ORD-007": ("Delivered but not received", "Tracking says delivered but I received nothing.", ("--nonreceipt",)),
    "ORD-008": ("Refund-ineligible loss", "The carrier confirmed loss. What happens next?", ()),
    "ORD-009": ("Due today", "Is my delivery late today?", ()),
}


def run_scenario(order_id, complaint):
    flags = SCENARIOS[order_id][2]
    command = [
        sys.executable, "-B", "-m", "src.cli", order_id, complaint,
        "--retrieval", "mock", *flags,
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True,
                            text=True, timeout=30, check=False)
    # Exit code 3 is an expected, safe outcome for review or unconfirmed action.
    if result.returncode not in {0, 3}:
        raise RuntimeError("The fixture runner could not execute.")
    output = json.loads(result.stdout)
    if not isinstance(output, dict):
        raise ValueError("Unexpected fixture result.")
    return output


def main():
    st.set_page_config(page_title="Customer Support Copilot", page_icon="📦")
    st.title("Customer Support Copilot")
    st.caption("Investigate a delivery complaint with a policy-gated support workflow.")
    st.info("Fixture demo: real LangGraph and local MCP protocol, mock policy retrieval, synthetic tracking, refunds and escalations. No live customer data, API key or database is required.")
    order_id = st.selectbox(
        "Choose a test scenario", list(SCENARIOS), index=1,
        format_func=lambda value: f"{value} — {SCENARIOS[value][0]}",
    )
    _, example, flags = SCENARIOS[order_id]
    with st.form(f"scenario_{order_id}"):
        complaint = st.text_area("Customer complaint", value=example, max_chars=500)
        if "--refund-history-clear" in flags:
            st.caption("This independent fixture explicitly attests that refund history is clear.")
        if "--nonreceipt" in flags:
            st.caption("This fixture explicitly confirms customer nonreceipt.")
        submitted = st.form_submit_button("Investigate order", type="primary")

    if submitted:
        if not complaint.strip():
            st.warning("Enter a complaint.")
            return
        try:
            with st.spinner("Checking order, policy and tracking…"):
                output = run_scenario(order_id, complaint.strip())
            st.session_state["result"] = (order_id, output)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            st.session_state.pop("result", None)
            st.error("The demonstration could not complete. No action is confirmed.")
            return

    saved = st.session_state.get("result")
    if not saved or saved[0] != order_id:
        return
    output = saved[1]
    status = output.get("status", "unknown")
    st.subheader("Customer response")
    message = output.get("customer_message", "No verified response available.")
    if status in {"completed", "action_confirmed"}:
        st.success(message)
    else:
        st.warning(message)

    decision = output.get("decision") or {}
    tracking = output.get("tracking") or {}
    order = output.get("order") or {}
    action = output.get("action") or {}
    cols = st.columns(3)
    cols[0].metric("Overdue", {True: "Yes", False: "No"}.get(output.get("overdue"), "Unknown"))
    cols[1].metric("Decision", str(decision.get("action", "—")).replace("_", " ").title())
    cols[2].metric("Outcome", str(status).replace("_", " ").title())
    if order:
        st.caption(f"Promised delivery: {order.get('promised_delivery_date', 'Unknown')}. Fixture date: 2026-12-16.")
    if decision.get("reason"):
        st.write(decision["reason"])

    st.subheader("Policy evidence")
    policies = output.get("retrieved_policies") or []
    if policies:
        st.table(policies)
    else:
        st.caption("No verified policy evidence.")
    st.subheader("Workflow trace")
    for node in output.get("execution_trace") or []:
        st.write("• " + node.replace("_", " "))
    with st.expander("Tracking and tool calls"):
        st.json({"tracking": tracking, "tool_calls": output.get("tool_calls", [])})
    with st.expander("Action request and confirmation"):
        st.json(action)
    with st.expander("Complete execution result"):
        st.json(output)
    st.download_button("Download execution JSON", json.dumps(output, indent=2),
                       file_name=f"{order_id}-fixture-result.json", mime="application/json")


if __name__ == "__main__":
    main()

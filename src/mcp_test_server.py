"""SYNTHETIC business services served over real MCP stdio communication.

Run as a subprocess: python -B -m src.mcp_test_server. No real carrier, refund,
or escalation service is contacted. Fixtures are read without mutation.
"""

import json
from pathlib import Path
from typing import Annotated

import anyio
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .orders import load_orders

DATA = Path(__file__).resolve().parents[1] / 'data'
tracking = json.loads((DATA / 'tracking_fixtures.json').read_text())
actions = json.loads((DATA / 'action_fixtures.json').read_text())
orders = {order.order_id: order for order in load_orders()}
server = FastMCP('Synthetic customer support fixture services')


async def fixture_response(fixture):
    if fixture['simulator']['behavior'] == 'timeout':
        # No response is sent: the MCP client's read timeout must expire.
        await anyio.sleep_forever()
    return fixture['tool_response']


@server.tool()
async def get_tracking(order_id: str, tracking_id: str) -> dict:
    """SYNTHETIC tracking fixture; intentionally preserves missing status."""
    if order_id not in orders or orders[order_id].tracking_id != tracking_id:
        raise ValueError('Unknown or mismatched synthetic order/tracking identifiers')
    return await fixture_response(tracking[tracking_id])


@server.tool()
async def request_escalation(order_id: str, reason: Annotated[str, Field(min_length=1)]) -> dict:
    """SYNTHETIC Logistics Support escalation; no real investigation is opened."""
    fixture = actions.get(order_id, {}).get('actions', {}).get('escalation')
    if fixture is None:
        raise ValueError('No synthetic escalation fixture for this order')
    return await fixture_response(fixture)


@server.tool()
async def request_refund(order_id: str, amount_cents: Annotated[int, Field(gt=0)], currency: str) -> dict:
    """SYNTHETIC Payments Support response; no money moves or authorization occurs."""
    fixture = actions.get(order_id, {}).get('actions', {}).get('refund')
    if fixture is None:
        raise ValueError('No synthetic refund fixture for this order')
    response = fixture['tool_response']
    if response is not None and (response['amount_cents'] != amount_cents or response['currency'] != currency):
        raise ValueError('Arguments do not match the synthetic refund fixture')
    return await fixture_response(fixture)


if __name__ == '__main__':
    server.run(transport='stdio')

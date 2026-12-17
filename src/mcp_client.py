"""MCP transport and response validation only; callers choose authorized actions."""

from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import sys
from typing import Annotated, Literal

import httpx
import jsonschema
from dotenv import dotenv_values
from mcp import ClientSession, McpError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints, ValidationError, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
Identifier = Annotated[str, StringConstraints(strict=True, min_length=1, pattern=r'^\S+$')]
TOOL_NAMES = {'tracking': 'get_tracking', 'escalation': 'request_escalation', 'refund': 'request_refund'}
EXPECTED_ARGUMENTS = {
    'tracking': {'order_id', 'tracking_id'},
    'escalation': {'order_id', 'reason'},
    'refund': {'order_id', 'amount_cents', 'currency'},
}


class MCPSetupError(RuntimeError):
    """Connection, discovery or argument-schema incompatibility; no fallback calls."""


class TrackingResponse(BaseModel):
    model_config = ConfigDict(extra='ignore')
    tracking_id: Identifier
    order_id: Identifier
    status: Literal['in_transit', 'delayed', 'delivered', 'lost']
    last_updated: str
    carrier: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]
    carrier_confirmed_loss: StrictBool

    @field_validator('last_updated')
    @classmethod
    def valid_timestamp(cls, value):
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if 'T' not in value or parsed.tzinfo is None:
            raise ValueError('last_updated must be an ISO timestamp with timezone')
        return value

    @model_validator(mode='after')
    def consistent_loss(self):
        if self.carrier_confirmed_loss != (self.status == 'lost'):
            raise ValueError('status and carrier_confirmed_loss contradict each other')
        return self


class ActionResponse(BaseModel):
    model_config = ConfigDict(extra='ignore')
    success: StrictBool
    order_id: Identifier
    action_type: Literal['refund', 'escalation']
    request_id: Identifier | None = None
    confirmation_id: Identifier | None = None

    @model_validator(mode='after')
    def confirmed(self):
        if self.success is not True:
            raise ValueError('Explicit success=true is required')
        if self.request_id is None and self.confirmation_id is None:
            raise ValueError('A request_id or confirmation_id is required')
        return self


def validate_tracking(payload, order_id: str, tracking_id: str) -> TrackingResponse:
    response = TrackingResponse.model_validate(payload)
    if response.order_id != order_id or response.tracking_id != tracking_id:
        raise ValueError('Tracking identifiers do not match the request')
    return response


def validate_action(payload, order_id: str, action_type: str) -> ActionResponse:
    response = ActionResponse.model_validate(payload)
    if response.order_id != order_id or response.action_type != action_type:
        raise ValueError('Action order_id or action_type does not match the request')
    return response


@dataclass(frozen=True)
class ToolOutcome:
    # invalid_response/tool_error describe validation/protocol failures, never
    # definitive business rejection. Only confirmed carries trusted typed data.
    status: Literal['confirmed', 'unconfirmed', 'invalid_response', 'tool_error']
    data: TrackingResponse | ActionResponse | None = None
    error_kind: str | None = None
    message: str | None = None


class SupportMCPClient:
    def __init__(self, session, *, timeout_seconds=5.0, simulated_services=False, tool_names=None):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('timeout_seconds must be finite and positive')
        self.session = session
        self.timeout_seconds = timeout_seconds
        self.simulated_services = simulated_services
        self.transport = 'stdio' if simulated_services else 'streamable-http'
        self.tool_names = dict(TOOL_NAMES if tool_names is None else tool_names)
        self.tools = {}

    async def discover_tools(self):
        """Retrieve names/input schemas via MCP, including paginated lists."""
        tools = {}
        cursor = None
        seen_cursors = set()
        try:
            while True:
                page = await self.session.list_tools(cursor=cursor)
                for tool in page.tools:
                    if tool.name in tools:
                        raise MCPSetupError('Duplicate tool name during discovery')
                    jsonschema.Draft202012Validator.check_schema(tool.inputSchema)
                    tools[tool.name] = tool.inputSchema
                cursor = page.nextCursor
                if cursor is None:
                    break
                if cursor in seen_cursors:
                    raise MCPSetupError('Repeated discovery cursor')
                seen_cursors.add(cursor)
        except MCPSetupError:
            raise
        except Exception as exc:
            raise MCPSetupError('MCP tool discovery failed') from exc
        if set(self.tool_names) != set(TOOL_NAMES):
            raise MCPSetupError('Tool mapping must define tracking, escalation and refund')
        for operation, name in self.tool_names.items():
            schema = tools.get(name)
            if not schema or schema.get('type') != 'object' or not EXPECTED_ARGUMENTS[operation] <= schema.get('properties', {}).keys():
                raise MCPSetupError(f'Missing or incompatible MCP tool: {name}')
        self.tools = tools
        return dict(tools)

    async def _call(self, operation, arguments):
        name = self.tool_names[operation]
        if name not in self.tools:
            raise MCPSetupError('Discover tools before calling them')
        try:
            jsonschema.validate(arguments, self.tools[name])
        except (jsonschema.ValidationError, jsonschema.SchemaError) as exc:
            raise MCPSetupError(f'Arguments do not match discovered schema for {name}') from exc
        try:
            result = await self.session.call_tool(
                name, arguments=arguments,
                read_timeout_seconds=timedelta(seconds=self.timeout_seconds),
            )
        except (TimeoutError, httpx.TimeoutException):
            return ToolOutcome('unconfirmed', error_kind='timeout', message='No confirmed response; execution outcome is unknown. Do not retry an action without reconciliation.')
        except McpError as exc:
            timeout = exc.error.code == 408
            return ToolOutcome('unconfirmed' if timeout or operation != 'tracking' else 'tool_error', error_kind='timeout' if timeout else 'mcp_error', message='No confirmed response. No success or business rejection can be inferred.')
        except ValidationError:
            return ToolOutcome('invalid_response', error_kind='validation_error', message='MCP response envelope failed SDK validation; no successful outcome is confirmed.')
        except RuntimeError:
            return ToolOutcome('unconfirmed', error_kind='sdk_error', message='MCP SDK rejected or could not complete the call; no successful outcome is confirmed.')
        except Exception:
            return ToolOutcome('unconfirmed', error_kind='transport_error', message='MCP call failed; execution outcome is unknown.')
        if result.isError:
            return ToolOutcome('tool_error', error_kind='mcp_tool_error', message='MCP tool reported an error; successful execution is not confirmed.')
        try:
            payload = result.structuredContent
            if payload is None:
                if len(result.content) != 1 or result.content[0].type != 'text':
                    raise ValueError('Expected one JSON text block or structuredContent')
                payload = json.loads(result.content[0].text)
            if operation == 'tracking':
                data = validate_tracking(payload, arguments['order_id'], arguments['tracking_id'])
            else:
                data = validate_action(payload, arguments['order_id'], operation)
        except (ValueError, TypeError, ValidationError):
            return ToolOutcome('invalid_response', error_kind='validation_error', message='Response failed validation; no successful outcome is confirmed.')
        return ToolOutcome('confirmed', data=data)

    async def get_tracking(self, order_id: str, tracking_id: str) -> ToolOutcome:
        return await self._call('tracking', {'order_id': order_id, 'tracking_id': tracking_id})

    async def request_escalation(self, order_id: str, reason: str) -> ToolOutcome:
        return await self._call('escalation', {'order_id': order_id, 'reason': reason})

    async def request_refund(self, order_id: str, amount_cents: int, currency: str) -> ToolOutcome:
        # Transport/schema validation only; policy authorization is the caller's job.
        return await self._call('refund', {'order_id': order_id, 'amount_cents': amount_cents, 'currency': currency})


@asynccontextmanager
async def connect_mcp(*, local=False, environ=None, env_file=None, timeout_seconds=5.0, tool_names=None):
    """Connect to MCP_SERVER_URL (Streamable HTTP) or a local stdio simulator.

    Missing/placeholder URL selects the explicitly labeled synthetic server.
    Configured connection failures raise; they NEVER silently switch an action
    to a simulator. Pass local=True to explicitly select local fixtures.
    """
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('timeout_seconds must be finite and positive')
    values = dict(dotenv_values(env_file or PROJECT_ROOT / '.env'))
    values.update(os.environ if environ is None else environ)
    url = (values.get('MCP_SERVER_URL') or '').strip()
    simulated = local or not url or '<' in url
    if not simulated and not url.startswith(('http://', 'https://')):
        raise MCPSetupError('MCP_SERVER_URL must be an HTTP(S) MCP endpoint')
    async with AsyncExitStack() as stack:
        try:
            if simulated:
                transport = stdio_client(StdioServerParameters(
                    command=sys.executable, args=['-B', '-m', 'src.mcp_test_server'],
                    cwd=str(PROJECT_ROOT),
                ))
            else:
                http_client = await stack.enter_async_context(httpx.AsyncClient(timeout=timeout_seconds))
                transport = streamable_http_client(url, http_client=http_client)
            streams = await stack.enter_async_context(transport)
            session = await stack.enter_async_context(ClientSession(
                streams[0], streams[1], read_timeout_seconds=timedelta(seconds=timeout_seconds),
            ))
            await session.initialize()
            client = SupportMCPClient(session, timeout_seconds=timeout_seconds, simulated_services=simulated, tool_names=tool_names)
            await client.discover_tools()
        except Exception as exc:
            # Let ExitStack clean up SDK task groups before exposing setup failure.
            setup_error = exc
        else:
            setup_error = None
        if setup_error is None:
            yield client
    if setup_error is not None:
        raise MCPSetupError('MCP connection or discovery failed; no business operation was sent') from setup_error

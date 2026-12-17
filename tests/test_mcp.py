"""Response-validation units, mocked SDK errors, and REAL MCP stdio tests.

Business service responses remain synthetic even in the real protocol tests.
"""

import copy
from datetime import timedelta
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from mcp import McpError
from mcp.types import CallToolResult, ErrorData, ListToolsResult, TextContent, Tool
from pydantic import ValidationError

from src.mcp_client import (
    ActionResponse, EXPECTED_ARGUMENTS, MCPSetupError, SupportMCPClient,
    TOOL_NAMES, TrackingResponse, connect_mcp, validate_action, validate_tracking,
)

DATA = Path(__file__).resolve().parents[1] / 'data'
TRACKING = json.loads((DATA / 'tracking_fixtures.json').read_text())
ACTIONS = json.loads((DATA / 'action_fixtures.json').read_text())


def schemas():
    tools = []
    for operation, name in TOOL_NAMES.items():
        properties = {arg: {'type': 'integer' if arg == 'amount_cents' else 'string'} for arg in EXPECTED_ARGUMENTS[operation]}
        tools.append(Tool(name=name, inputSchema={'type':'object', 'properties':properties, 'required':list(properties)}))
    return tools


def result(payload, structured=True):
    if structured:
        return CallToolResult(content=[], structuredContent=payload)
    return CallToolResult(content=[TextContent(type='text', text=json.dumps(payload))])


class ExternalResponseValidationTests(unittest.TestCase):
    def setUp(self):
        self.tracking = copy.deepcopy(TRACKING['TRK-001']['tool_response'])
        self.action = copy.deepcopy(ACTIONS['ORD-006']['actions']['refund']['tool_response'])

    def test_successful_tracking_and_confirmed_loss(self):
        response = validate_tracking(self.tracking, 'ORD-001', 'TRK-001')
        self.assertIsInstance(response, TrackingResponse)
        self.assertEqual(response.status, 'in_transit')
        lost = TRACKING['TRK-006']['tool_response']
        self.assertIs(validate_tracking(lost, 'ORD-006','TRK-006').carrier_confirmed_loss, True)

    def test_every_required_tracking_field_is_required(self):
        for field in self.tracking:
            with self.subTest(field=field):
                payload = dict(self.tracking)
                del payload[field]
                with self.assertRaises(ValidationError):
                    validate_tracking(payload, 'ORD-001', 'TRK-001')

    def test_invalid_tracking_fields_and_contradictions(self):
        for field, value in (
            ('status','unknown'), ('carrier_confirmed_loss','false'),
            ('carrier_confirmed_loss',0), ('carrier',' '), ('order_id',123),
            ('tracking_id',''), ('last_updated','yesterday'),
            ('last_updated','2026-12-16T09:00:00'),
            ('status','lost'), ('carrier_confirmed_loss', True),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    validate_tracking(dict(self.tracking, **{field:value}), 'ORD-001','TRK-001')

    def test_mismatched_order_and_tracking_identifiers(self):
        for oid, tid in (('ORD-002','TRK-001'), ('ORD-001','TRK-002')):
            with self.subTest(order_id=oid, tracking_id=tid):
                with self.assertRaisesRegex(ValueError,'identifiers'):
                    validate_tracking(self.tracking,oid,tid)

    def test_successful_escalation_and_refund(self):
        for oid, action in (('ORD-002','escalation'), ('ORD-006','refund')):
            with self.subTest(action=action):
                payload = ACTIONS[oid]['actions'][action]['tool_response']
                response = validate_action(payload, oid, action)
                self.assertIsInstance(response, ActionResponse)
                self.assertIs(response.success, True)
                self.assertTrue(response.request_id)

    def test_confirmation_id_is_accepted(self):
        payload = dict(self.action)
        payload['confirmation_id'] = payload.pop('request_id')
        self.assertEqual(validate_action(payload,'ORD-006','refund').confirmation_id, 'REF-006')

    def test_invalid_action_success_identifier_and_type(self):
        changes = [
            {'success':False}, {'success':'true'}, {'success':1},
            {'request_id':None}, {'request_id':' '}, {'request_id':123},
            {'order_id':'ORD-007'}, {'action_type':'escalation'},
        ]
        for changeset in changes:
            with self.subTest(changeset=changeset):
                with self.assertRaises(ValueError):
                    validate_action(dict(self.action, **changeset),'ORD-006','refund')
        for field in ('success','order_id','action_type','request_id'):
            with self.subTest(missing=field):
                payload = dict(self.action)
                del payload[field]
                with self.assertRaises(ValueError):
                    validate_action(payload,'ORD-006','refund')


class MockedMCPClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = AsyncMock()
        self.session.list_tools.return_value = ListToolsResult(tools=schemas())
        self.client = SupportMCPClient(self.session)
        await self.client.discover_tools()

    async def test_structured_and_json_text_payloads(self):
        for structured in (True,False):
            with self.subTest(structured=structured):
                self.session.call_tool.return_value = result(TRACKING['TRK-001']['tool_response'],structured)
                response = await self.client.get_tracking('ORD-001','TRK-001')
                self.assertEqual(response.status,'confirmed')
                self.session.call_tool.assert_awaited_with('get_tracking',arguments={'order_id':'ORD-001','tracking_id':'TRK-001'},read_timeout_seconds=timedelta(seconds=5))

    async def test_missing_status_returns_invalid_response(self):
        self.session.call_tool.return_value = result(TRACKING['TRK-003']['tool_response'])
        response = await self.client.get_tracking('ORD-003','TRK-003')
        self.assertEqual(response.status,'invalid_response')
        self.assertIsNone(response.data)

    async def test_mismatched_tracking_order_returns_invalid_response(self):
        self.session.call_tool.return_value = result(TRACKING['TRK-001']['tool_response'])
        self.assertEqual((await self.client.get_tracking('ORD-002','TRK-001')).status,'invalid_response')

    async def test_invalid_action_response_is_never_confirmed(self):
        payload = dict(ACTIONS['ORD-006']['actions']['refund']['tool_response'],success=False)
        self.session.call_tool.return_value = result(payload)
        response = await self.client.request_refund('ORD-006',18900,'USD')
        self.assertEqual(response.status,'invalid_response')
        self.assertIsNone(response.data)

    async def test_timeouts_are_unconfirmed_for_tracking_and_actions(self):
        for error in (TimeoutError(), httpx.ReadTimeout('mock timeout'), McpError(ErrorData(code=408,message='mock MCP timeout'))):
            for operation in ('tracking','refund','escalation'):
                with self.subTest(error=type(error),operation=operation):
                    self.session.call_tool.side_effect = error
                    if operation == 'tracking':
                        outcome = await self.client.get_tracking('ORD-004','TRK-004')
                    elif operation == 'refund':
                        outcome = await self.client.request_refund('ORD-006',18900,'USD')
                    else:
                        outcome = await self.client.request_escalation('ORD-005','overdue_undelivered')
                    self.assertEqual(outcome.status,'unconfirmed')
                    self.assertEqual(outcome.error_kind,'timeout')
                    self.assertIsNone(outcome.data)
        # Exactly one attempt per request, without an automatic retry.
        self.assertEqual(self.session.call_tool.await_count,9)

    async def test_mcp_errors_and_transport_failure(self):
        self.session.call_tool.return_value = CallToolResult(isError=True, content=[])
        outcome = await self.client.request_escalation('ORD-002','investigate')
        self.assertEqual(outcome.status,'tool_error')
        self.assertIsNone(outcome.data)
        self.session.call_tool.side_effect = McpError(ErrorData(code=-32603,message='mock server error'))
        self.assertEqual((await self.client.request_escalation('ORD-002','investigate')).status,'unconfirmed')
        self.session.call_tool.side_effect = ConnectionError('mock disconnect')
        self.assertEqual((await self.client.request_refund('ORD-006',18900,'USD')).status,'unconfirmed')

    async def test_sdk_response_rejection_is_explicit(self):
        self.session.call_tool.side_effect = RuntimeError('Invalid structured content returned by tool')
        outcome = await self.client.request_refund('ORD-006',18900,'USD')
        self.assertEqual(outcome.status,'unconfirmed')
        self.assertEqual(outcome.error_kind,'sdk_error')
        self.assertIsNone(outcome.data)

    async def test_malformed_json_and_empty_payload(self):
        for raw in ('not JSON', 'null', '[]'):
            with self.subTest(raw=raw):
                self.session.call_tool.return_value = CallToolResult(content=[TextContent(type='text',text=raw)])
                self.assertEqual((await self.client.get_tracking('ORD-001','TRK-001')).status,'invalid_response')
        self.session.call_tool.return_value = CallToolResult(content=[])
        self.assertEqual((await self.client.get_tracking('ORD-001','TRK-001')).status,'invalid_response')

    async def test_arguments_checked_before_calling_server(self):
        with self.assertRaises(MCPSetupError):
            await self.client.request_refund('ORD-006',True,'USD')
        self.session.call_tool.assert_not_awaited()

    async def test_discovery_requires_compatible_tools(self):
        self.session.list_tools.return_value = ListToolsResult(tools=[])
        with self.assertRaisesRegex(MCPSetupError,'Missing or incompatible'):
            await SupportMCPClient(self.session).discover_tools()

    async def test_paginated_discovery(self):
        tools = schemas()
        self.session.list_tools.side_effect = [ListToolsResult(tools=tools[:1],nextCursor='page2'), ListToolsResult(tools=tools[1:])]
        found = await SupportMCPClient(self.session).discover_tools()
        self.assertEqual(set(found),set(TOOL_NAMES.values()))
        self.assertEqual(self.session.list_tools.call_args.kwargs,{'cursor':'page2'})

    async def test_invalid_timeout_is_rejected(self):
        for timeout in (0,-1,float('inf'),float('nan')):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    SupportMCPClient(self.session,timeout_seconds=timeout)

    async def test_configured_server_failure_never_silently_uses_fixtures(self):
        with patch('src.mcp_client.streamable_http_client', side_effect=ConnectionError('mock unavailable server')), patch('src.mcp_client.stdio_client') as local:
            with self.assertRaises(MCPSetupError):
                async with connect_mcp(environ={'MCP_SERVER_URL':'https://unavailable.invalid/mcp'}):
                    self.fail('Unavailable connection must not yield a client')
            local.assert_not_called()


class RealMCPStdioTests(unittest.IsolatedAsyncioTestCase):
    """Real initialize/tools-list/tools-call messages to a synthetic subprocess."""

    async def test_discovery_tracking_and_action_calls_over_real_mcp(self):
        async with connect_mcp(local=True) as client:
            self.assertIs(client.simulated_services,True)
            self.assertEqual(client.transport,'stdio')
            self.assertEqual(set(client.tools),set(TOOL_NAMES.values()))
            for operation,name in TOOL_NAMES.items():
                self.assertEqual(set(client.tools[name]['required']),EXPECTED_ARGUMENTS[operation])
            for oid,tid,status in (('ORD-001','TRK-001','in_transit'),('ORD-006','TRK-006','lost'),('ORD-007','TRK-007','delivered')):
                with self.subTest(order=oid):
                    outcome = await client.get_tracking(oid,tid)
                    self.assertEqual(outcome.status,'confirmed')
                    self.assertEqual(outcome.data.status,status)
            malformed = await client.get_tracking('ORD-003','TRK-003')
            self.assertEqual(malformed.status,'invalid_response')
            escalation = await client.request_escalation('ORD-002','overdue_undelivered')
            self.assertEqual(escalation.status,'confirmed')
            self.assertEqual(escalation.data.request_id,'ESC-002')
            refund = await client.request_refund('ORD-006',18900,'USD')
            self.assertEqual(refund.status,'confirmed')
            self.assertEqual(refund.data.request_id,'REF-006')
            missing_fixture = await client.request_escalation('ORD-001','test unavailable fixture')
            self.assertEqual(missing_fixture.status,'tool_error')

    async def test_actual_read_timeouts_are_unconfirmed_and_session_remains_usable(self):
        # No configured URL selects the explicitly labeled local fallback.
        async with connect_mcp(environ={}) as client:
            self.assertIs(client.simulated_services,True)
            client.timeout_seconds = 0.05
            tracking = await client.get_tracking('ORD-004','TRK-004')
            escalation = await client.request_escalation('ORD-005','overdue_undelivered')
            for outcome in (tracking,escalation):
                self.assertEqual(outcome.status,'unconfirmed')
                self.assertEqual(outcome.error_kind,'timeout')
                self.assertIsNone(outcome.data)
            client.timeout_seconds = 5
            self.assertEqual((await client.get_tracking('ORD-009','TRK-009')).status,'confirmed')


if __name__ == '__main__':
    unittest.main()

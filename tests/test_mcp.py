"""Exercise the installed MCP transport without any astronomy requests."""

import importlib.util
import sys
from unittest import IsolatedAsyncioTestCase, skipUnless


@skipUnless(importlib.util.find_spec("mcp"), "install the mcp extra")
class ServerTest(IsolatedAsyncioTestCase):
    async def test_stdio(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server = StdioServerParameters(command=sys.executable, args=["-m", "xrayhunt.mcp_server"])
        async with (
            stdio_client(server) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            names = {tool.name for tool in (await client.list_tools()).tools}
            self.assertTrue(
                {
                    "hunt_chandra_recurrent_agn",
                    "hunt_fermi_unassociated",
                    "hardness",
                    "stellar_comparison",
                    "verify_run",
                }
                <= names
            )
            reply = await client.call_tool(
                "hardness", {"soft": 4, "hard": 10, "off_soft": 2, "off_hard": 2, "alpha": 0.5}
            )
            self.assertFalse(reply.isError)
            self.assertIn("0.5", reply.content[0].text)

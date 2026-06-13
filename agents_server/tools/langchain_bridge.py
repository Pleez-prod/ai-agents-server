"""LangChain tool wrappers for MCP server tools.

Bridges the MCP client with LangChain/LangGraph's tool interface,
allowing agents to call MCP tools as if they were native LangChain tools.
"""

from typing import Any

from langchain_core.tools import StructuredTool

from agents_server.tools.mcp_client import MCPClient


def create_mcp_tool(
    tool_name: str,
    description: str,
    mcp_client: MCPClient,
    parameters_schema: dict[str, Any] | None = None,
) -> StructuredTool:
    """Create a LangChain StructuredTool that wraps an MCP tool call.

    Args:
        tool_name: The MCP tool name.
        description: Human-readable description for the LLM.
        mcp_client: Initialized MCP client with active session.
        parameters_schema: Optional JSON schema for tool arguments.

    Returns:
        A LangChain StructuredTool instance.
    """

    async def _invoke(**kwargs: Any) -> str:
        """Invoke the MCP tool and return result as string."""
        import json

        result = await mcp_client.call_tool(tool_name, arguments=kwargs)
        # LangChain tools must return strings
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False)
        return str(result)

    return StructuredTool.from_function(
        coroutine=_invoke,
        name=tool_name,
        description=description,
    )


async def create_tools_from_mcp(
    mcp_client: MCPClient,
    tool_filter: list[str] | None = None,
) -> list[StructuredTool]:
    """Dynamically create LangChain tools from MCP server's tool list.

    Fetches available tools from the MCP server and wraps each one
    as a LangChain StructuredTool.

    Args:
        mcp_client: Initialized MCP client with active session.
        tool_filter: Optional list of tool names to include.
            If None, all tools are included.

    Returns:
        List of LangChain StructuredTool instances.
    """
    mcp_tools = await mcp_client.list_tools()

    langchain_tools = []
    for tool_def in mcp_tools:
        name = tool_def.get("name", "")
        if tool_filter and name not in tool_filter:
            continue

        description = tool_def.get("description", f"MCP tool: {name}")
        schema = tool_def.get("inputSchema")

        lc_tool = create_mcp_tool(
            tool_name=name,
            description=description,
            mcp_client=mcp_client,
            parameters_schema=schema,
        )
        langchain_tools.append(lc_tool)

    return langchain_tools

"""This module handles the setup and management of the MCP Client.

MCP (Multi-Server Capability Protocol) is a protocol that allows the agent to
discover and interact with tools hosted on different servers. This module
provides a centralized way to manage the MCP client and the tools that are
available through it.

The module uses a global MCP client and a cache for tools to avoid repeated
initialization. It also provides functions to get tools from specific servers,
or all servers, and to manage the server configurations.

Key Features:
- Initializes and manages a global MCP client.
- Caches tools to improve performance.
- Provides functions to get tools from specific servers (e.g., `get_deepwiki_tools`).
- Allows dynamic addition and removal of MCP servers.
- Provides a way to clear the cache for testing purposes.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, cast

from langchain_mcp_adapters.client import (  # type: ignore[import-untyped]
    MultiServerMCPClient,
)

logger = logging.getLogger(__name__)

# Global MCP client and tools cache
_mcp_client: Optional[MultiServerMCPClient] = None
_mcp_tools_cache: Dict[str, List[Callable[..., Any]]] = {}

# MCP Server configurations
MCP_SERVERS = {
    "deepwiki": {
        "url": "https://mcp.deepwiki.com/mcp",
        "transport": "streamable_http",
    },
    # Add more MCP servers here as needed
    # "context7": {
    #     "url": "https://mcp.context7.com/sse",
    #     "transport": "sse",
    # },
}


async def get_mcp_client(
    server_configs: Optional[Dict[str, Any]] = None,
) -> Optional[MultiServerMCPClient]:
    """Get or initialize the MCP client with the given server configurations.

    This function manages the lifecycle of the MCP client. If `server_configs`
    is provided, it creates a new client for those specific servers. Otherwise,
    it uses a global client for all configured servers, initializing it if
    necessary. This allows for both shared and dedicated MCP clients.

    Args:
        server_configs (Optional[Dict[str, Any]]): A dictionary of server
            configurations. If None, the global client is used.

    Returns:
        Optional[MultiServerMCPClient]: The MCP client instance, or None if
            initialization fails.
    """
    global _mcp_client

    # If specific server configs provided, create a dedicated client for them
    if server_configs is not None:
        try:
            client = MultiServerMCPClient(server_configs)  # pyright: ignore[reportArgumentType]
            logger.info(
                f"Created MCP client with servers: {list(server_configs.keys())}"
            )
            return client
        except Exception as e:
            logger.error("Failed to create MCP client: %s", e)
            return None

    # Otherwise, use global client for all servers (backward compatibility)
    if _mcp_client is None:
        try:
            _mcp_client = MultiServerMCPClient(MCP_SERVERS)  # pyright: ignore[reportArgumentType]
            logger.info(
                f"Initialized global MCP client with servers: {list(MCP_SERVERS.keys())}"
            )
        except Exception as e:
            logger.error("Failed to initialize global MCP client: %s", e)
            return None
    return _mcp_client


async def get_mcp_tools(server_name: str) -> List[Callable[..., Any]]:
    """Get MCP tools for a specific server, initializing the client if needed.

    This function retrieves tools from a specific MCP server. It uses a cache
    to avoid repeated requests. If the tools are not in the cache, it
    initializes a client for the server, gets the tools, and caches them.

    Args:
        server_name (str): The name of the server to get tools from.

    Returns:
        List[Callable[..., Any]]: A list of tools available on the server.
    """
    global _mcp_tools_cache

    # Return cached tools if available
    if server_name in _mcp_tools_cache:
        return _mcp_tools_cache[server_name]

    # Check if server exists in configuration
    if server_name not in MCP_SERVERS:
        logger.warning(f"MCP server '{server_name}' not found in configuration")
        _mcp_tools_cache[server_name] = []
        return []

    try:
        # Create server-specific client instead of using global singleton
        server_config = {server_name: MCP_SERVERS[server_name]}
        client = await get_mcp_client(server_config)
        if client is None:
            _mcp_tools_cache[server_name] = []
            return []

        # Get all tools from this specific server
        all_tools = await client.get_tools()
        tools = cast(List[Callable[..., Any]], all_tools)

        _mcp_tools_cache[server_name] = tools
        logger.info(f"Loaded {len(tools)} tools from MCP server '{server_name}'")
        return tools
    except Exception as e:
        logger.warning(f"Failed to load tools from MCP server '{server_name}': %s", e)
        _mcp_tools_cache[server_name] = []
        return []


async def get_deepwiki_tools() -> List[Callable[..., Any]]:
    """Get DeepWiki MCP tools.

    This is a convenience function that retrieves tools from the "deepwiki"
    MCP server. It's a shortcut for `get_mcp_tools("deepwiki")`.

    Returns:
        List[Callable[..., Any]]: A list of tools available on the deepwiki server.
    """
    return await get_mcp_tools("deepwiki")


async def get_all_mcp_tools() -> List[Callable[..., Any]]:
    """Get all tools from all configured MCP servers.

    This function iterates through all the configured MCP servers and collects
    all the available tools from each of them.

    Returns:
        List[Callable[..., Any]]: A list of all tools from all configured servers.
    """
    all_tools = []
    for server_name in MCP_SERVERS.keys():
        tools = await get_mcp_tools(server_name)
        all_tools.extend(tools)
    return all_tools


def add_mcp_server(name: str, config: Dict[str, Any]) -> None:
    """Add a new MCP server configuration.

    This function allows you to dynamically add a new MCP server to the
    configuration. It also clears the cache to force re-initialization of the
    client with the new configuration.

    Args:
        name (str): The name of the new server.
        config (Dict[str, Any]): The configuration for the new server.
    """
    MCP_SERVERS[name] = config
    # Clear client to force reinitialization with new config
    clear_mcp_cache()


def remove_mcp_server(name: str) -> None:
    """Remove an MCP server configuration.

    This function allows you to dynamically remove an MCP server from the
    configuration. It also clears the cache to force re-initialization of the
    client with the new configuration.

    Args:
        name (str): The name of the server to remove.
    """
    if name in MCP_SERVERS:
        del MCP_SERVERS[name]
        # Clear client to force reinitialization with new config
        clear_mcp_cache()


def clear_mcp_cache() -> None:
    """Clear the MCP client and tools cache.

    This function is useful for testing, as it allows you to reset the state
    of the MCP client and tools cache. This ensures that each test runs in a
    clean environment.
    """
    global _mcp_client, _mcp_tools_cache
    _mcp_client = None
    _mcp_tools_cache = {}

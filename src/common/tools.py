"""This module provides a set of tools for the agent to use.

Tools are functions that the agent can call to perform specific tasks, such
as searching the web, accessing a database, or interacting with an API. This
module is designed to be a central repository for all the tools available to
the agent.

Each tool is a simple function that takes a set of arguments and returns a
result. The agent can then use this result to inform its next action.

The module includes:
- A web search tool (`web_search`) that uses the Tavily search engine.
- A function (`get_tools`) that dynamically loads the available tools based
  on the agent's configuration.

You can add your own tools to this module by creating a new function and
adding it to the `get_tools` function.
"""

import logging
from typing import Any, Callable, List, Optional, cast

from langchain_tavily import TavilySearch
from langgraph.runtime import get_runtime

from common.context import Context
from common.mcp import get_deepwiki_tools

logger = logging.getLogger(__name__)


async def web_search(query: str) -> Optional[dict[str, Any]]:
    """Perform a web search using the Tavily search engine.

    This tool is designed to provide comprehensive, accurate, and trusted
    results from the web. It is particularly useful for answering questions
    about current events or for finding information that is not in the
    agent's training data.

    Args:
        query (str): The search query to send to the Tavily search engine.

    Returns:
        Optional[dict[str, Any]]: A dictionary containing the search results,
            or None if the search fails.
    """
    runtime = get_runtime(Context)
    wrapped = TavilySearch(max_results=runtime.context.max_search_results)
    return cast(dict[str, Any], await wrapped.ainvoke({"query": query}))


async def get_tools() -> List[Callable[..., Any]]:
    """Get all available tools based on the current configuration.

    This function acts as a tool loader, dynamically assembling a list of
    available tools based on the agent's configuration. This allows for a
    flexible and extensible tool system, where tools can be enabled or
    disabled without changing the agent's core logic.

    Returns:
        List[Callable[..., Any]]: A list of the available tool functions.
    """
    tools = [web_search]

    runtime = get_runtime(Context)

    if runtime.context.enable_deepwiki:
        deepwiki_tools = await get_deepwiki_tools()
        tools.extend(deepwiki_tools)
        logger.info(f"Loaded {len(deepwiki_tools)} deepwiki tools")

    return tools

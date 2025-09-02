"""This module defines the configurable parameters for the agent.

This module uses a dataclass, `Context`, to centralize all the configurable
parameters for the agent. This approach allows for easy management of settings
such as the system prompt, the language model to be used, and other operational
parameters.

The `Context` class is designed to be initialized with default values, which can
be overridden by environment variables. This provides a flexible configuration
system that can be adapted to different environments without changing the code.

Example:
    To change the model, you can set the `MODEL` environment variable:
    ```bash
    export MODEL="openai:gpt-4"
    ```
    Or you can initialize the Context with a specific value:
    ```python
    from common.context import Context
    context = Context(model="openai:gpt-4")
    ```
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from . import prompts


@dataclass(kw_only=True)
class Context:
    """The context for the agent, holding all configurable parameters.

    This dataclass centralizes the configuration of the agent. It is designed
    to be initialized with default values that can be overridden by environment

    variables. This allows for flexible configuration without modifying the
    codebase.

    Attributes:
        system_prompt (str): The system prompt to use for the agent's interactions.
            This prompt sets the context and behavior for the agent.
        model (str): The name of the language model to use for the agent's main
            interactions. The format should be "provider:model-name".
        max_search_results (int): The maximum number of search results to return
            for each search query.
        enable_deepwiki (bool): A flag to enable or disable the DeepWiki MCP tool,
            which provides access to open source project documentation.
    """

    system_prompt: str = field(
        default=prompts.SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt to use for the agent's interactions. "
            "This prompt sets the context and behavior for the agent.",
        },
    )

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="qwen:qwen-flash",
        metadata={
            "description": "The name of the language model to use for the agent's main interactions. "
            "Should be in the form: provider:model-name.",
            "json_schema_extra": {"langgraph_nodes": ["call_model"]},
        },
    )

    max_search_results: int = field(
        default=5,
        metadata={
            "description": "The maximum number of search results to return for each search query.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    enable_deepwiki: bool = field(
        default=False,
        metadata={
            "description": "Whether to enable the DeepWiki MCP tool for accessing open source project documentation.",
            "json_schema_extra": {"langgraph_nodes": ["tools"]},
        },
    )

    def __post_init__(self) -> None:
        """Fetch environment variables for attributes that were not passed as arguments.

        This method is called after the dataclass is initialized. It iterates
        through the fields of the dataclass and checks if their current value
        is the default. If it is, it tries to override the value with the
        corresponding environment variable.

        This allows for a flexible configuration system where command-line
        arguments or explicit settings in code take precedence over environment
        variables.
        """
        import os
        from dataclasses import fields

        for f in fields(self):
            if not f.init:
                continue

            current_value = getattr(self, f.name)
            default_value = f.default
            env_var_name = f.name.upper()
            env_value = os.environ.get(env_var_name)

            # Only override with environment variable if current value equals default
            # This preserves explicit configuration from LangGraph configurable
            if current_value == default_value and env_value is not None:
                if isinstance(default_value, bool):
                    # Handle boolean environment variables
                    env_bool_value = env_value.lower() in ("true", "1", "yes", "on")
                    setattr(self, f.name, env_bool_value)
                else:
                    setattr(self, f.name, env_value)

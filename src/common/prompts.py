"""This module contains the default prompts used by the agent.

Prompts are a crucial part of a language model's behavior. They provide the
context and instructions that guide the model's responses. This module
centralizes the default prompts, making them easy to manage and customize.

You can modify the prompts in this file to change the agent's behavior.
For example, you could give the agent a different persona, or provide it
with specific instructions on how to handle certain types of queries.

Attributes:
    SYSTEM_PROMPT (str): The default system prompt for the agent. This prompt
        is used to set the overall behavior and context for the agent's
        interactions. It includes a placeholder for the system time, which
        can be used to provide the agent with up-to-date information.
"""

SYSTEM_PROMPT = """You are a helpful AI assistant.

System time: {system_time}"""

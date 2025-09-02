"""This module provides utility and helper functions for the agent.

These functions are designed to be reusable across different parts of the
agent's codebase. They include functionalities such as:
- Extracting text content from messages.
- Loading chat models from different providers.

The goal is to centralize common operations, making the code more modular
and easier to maintain.
"""

from typing import Union

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama

from .models import create_gemini_model, create_ollama_model


def get_message_text(msg: BaseMessage) -> str:
    """Get the text content of a message.

    This function extracts the text content from a `BaseMessage` object. It
    handles different types of content, such as strings and dictionaries,
    ensuring that the text is always returned in a consistent format.

    Args:
        msg (BaseMessage): The message object to extract text from.

    Returns:
        str: The text content of the message.
    """
    content = msg.content
    if isinstance(content, str):
        return content
    elif isinstance(content, dict):
        return content.get("text", "")
    else:
        txts = [c if isinstance(c, str) else (c.get("text") or "") for c in content]
        return "".join(txts).strip()


def load_chat_model(
    fully_specified_name: str,
) -> Union[BaseChatModel, ChatOllama]:
    """Load a chat model from a fully specified name.

    This function acts as a factory for creating chat models. It takes a
    fully specified name in the format 'provider:model' and delegates to the
    appropriate model creation function based on the provider.

    This allows for a flexible and extensible way to load models from
    different providers without changing the agent's core logic.

    Args:
        fully_specified_name (str): A string in the format 'provider:model'.

    Returns:
        Union[BaseChatModel, ChatQwQ, ChatQwen]: An instance of the
            specified chat model.

    Raises:
        ValueError: If the provider is not supported.
    """
    provider, model = fully_specified_name.split(":", maxsplit=1)
    provider = provider.lower()


    if provider == "ollama":
        return create_ollama_model(model)
    elif provider == "gemini":
        return create_gemini_model(model)
    else:
        # Use standard langchain initialization for other providers
        return init_chat_model(model, model_provider=provider)

"""This module defines the state for the streaming chatbot.

The state is very simple, containing just a list of messages to maintain the
conversation history. This allows the chatbot to have a memory of the
conversation and to respond to questions in context.

The `State` class is a dataclass with a single attribute, `messages`. This
attribute is a sequence of `AnyMessage` objects, and it is annotated with
`add_messages` to ensure that new messages are merged with existing ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated
from langgraph.graph import MessagesState


@dataclass
class State(TypedDict):
    """Represents the state of the chatbot.

    Attributes:
        messages (Sequence[AnyMessage]): A list of messages in the
            conversation. The `add_messages` annotation ensures that new
            messages are appended to the list.
    """
    messages: Annotated[list[AnyMessage], add_messages]


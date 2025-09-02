"""This module defines the graph for the streaming chatbot.

The graph is very simple, consisting of a single node that calls the language
model. The `call_model` function is responsible for taking the current state
of the conversation, calling the model, and returning the model's response.

The graph is built using the `StateGraph` class from the `langgraph` library.
The state of the graph is defined in the `State` class in the `state` module.

The `stream` method of the graph is used to get a streaming response from the
model. This allows the chatbot to display the model's response as it is being
generated, creating a more interactive user experience.
"""

from langgraph.graph import StateGraph, START, END
from ..common.prompts import SYSTEM_PROMPT
from .state import State
from ..common.models import create_ollama_model
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import MemorySaver


async def call_model(state: State) -> State:
    """Call the language model to get its next response.

    Args:
        state (State): The current state of the conversation.

    Returns:
        State: The updated state with the model's response.
    """

    model = create_ollama_model("ollama:gemma3:12b")
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = await model.ainvoke(state["messages"])
    return {"messages": [response]}


# Determine whether to end or summarize the conversation
def should_continue(state: State):
    """Return the next node to execute."""

    messages = state["messages"]

    # Otherwise we can just end
    return END


# Define a new graph
builder = StateGraph(State)

# Add a single node to the graph
builder.add_node("chatbot", call_model)

# Set the entrypoint and finish point of the graph
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", should_continue)
builder.add_edge("chatbot", END)
# builder.set_entry_point("chatbot")
# builder.set_finish_point("chatbot")


memory = MemorySaver()
# Compile the builder into an executable graph
graph = builder.compile(checkpointer=memory)

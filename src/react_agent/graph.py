"""This module defines the graph for a custom Reasoning and Action (ReAct) agent.

The ReAct agent is a type of agent that can reason about a problem, take
actions to solve it, and learn from the results. This is achieved by creating
a graph of nodes, where each node represents a step in the reasoning process.

The graph in this module is designed to work with a chat model that has tool
calling support. It consists of two main nodes:
- `call_model`: This node calls the language model to get its next action.
- `tools`: This node executes the tools that the model has chosen.

The graph cycles between these two nodes, allowing the agent to reason and
act in a loop. This process continues until the agent has found a solution
to the problem, or until it reaches a maximum number of steps.

The graph is built using the `StateGraph` class from the `langgraph` library.
This class provides a flexible way to define and execute complex graphs of
nodes.
"""

from datetime import UTC, datetime
from typing import Dict, List, Literal, cast

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from common.context import Context
from common.tools import get_tools
from common.utils import load_chat_model
from react_agent.state import InputState, State

# Define the function that calls the model


async def call_model(
    state: State, runtime: Runtime[Context]
) -> Dict[str, List[AIMessage]]:
    """Call the language model to get its next action.

    This function is the core of the ReAct agent. It takes the current state
    of the conversation, prepares a prompt for the language model, and then

    calls the model to get its response.

    The response from the model is an `AIMessage` object, which can contain
    either a text response or a set of tool calls. If the message contains
    tool calls, the agent will execute the tools and then call the model
s    again with the results.

    Args:
        state (State): The current state of the conversation.
        runtime (Runtime[Context]): The runtime context for the agent.

    Returns:
        Dict[str, List[AIMessage]]: A dictionary containing the model's
            response message.
    """
    # Get available tools based on configuration
    available_tools = await get_tools()

    # Initialize the model with tool binding. Change the model or add more tools here.
    model = load_chat_model(runtime.context.model).bind_tools(available_tools)

    # Format the system prompt. Customize this to change the agent's behavior.
    system_message = runtime.context.system_prompt.format(
        system_time=datetime.now(tz=UTC).isoformat()
    )

    # Get the model's response
    response = cast(
        AIMessage,
        await model.ainvoke(
            [{"role": "system", "content": system_message}, *state.messages]
        ),
    )

    # Handle the case when it's the last step and the model still wants to use a tool
    if state.is_last_step and response.tool_calls:
        return {
            "messages": [
                AIMessage(
                    id=response.id,
                    content="Sorry, I could not find an answer to your question in the specified number of steps.",
                )
            ]
        }

    # Return the model's response as a list to be added to existing messages
    return {"messages": [response]}


async def dynamic_tools_node(
    state: State, runtime: Runtime[Context]
) -> Dict[str, List[ToolMessage]]:
    """Execute tools dynamically based on the current configuration.

    This function is responsible for executing the tools that the language
    model has chosen. It gets the available tools based on the current
    configuration, creates a `ToolNode` with these tools, and then executes
    the tool node.

    The `ToolNode` is a pre-built node from the `langgraph` library that
    handles the execution of tools and the formatting of the results.

    Args:
        state (State): The current state of the conversation.
        runtime (Runtime[Context]): The runtime context for the agent.

    Returns:
        Dict[str, List[ToolMessage]]: A dictionary containing the results
            of the tool calls.
    """
    # Get available tools based on configuration
    available_tools = await get_tools()

    # Create a ToolNode with the available tools
    tool_node = ToolNode(available_tools)

    # Execute the tool node
    result = await tool_node.ainvoke(state)

    return cast(Dict[str, List[ToolMessage]], result)


# Define a new graph

builder = StateGraph(State, input_schema=InputState, context_schema=Context)

# Define the two nodes we will cycle between
builder.add_node(call_model)
builder.add_node("tools", dynamic_tools_node)

# Set the entrypoint as `call_model`
# This means that this node is the first one called
builder.add_edge("__start__", "call_model")


def route_model_output(state: State) -> Literal["__end__", "tools"]:
    """Determine the next node to call based on the model's output.

    This function is a conditional edge that routes the conversation to the
    next node based on the output of the `call_model` node.

    If the model's last message contains tool calls, the function returns
    "tools", which tells the graph to call the `tools` node next. Otherwise,
    it returns "__end__", which tells the graph to end the conversation.

    Args:
        state (State): The current state of the conversation.

    Returns:
        Literal["__end__", "tools"]: The name of the next node to call.
    """
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(
            f"Expected AIMessage in output edges, but got {type(last_message).__name__}"
        )
    # If there is no tool call, then we finish
    if not last_message.tool_calls:
        return "__end__"
    # Otherwise we execute the requested actions
    return "tools"


# Add a conditional edge to determine the next step after `call_model`
builder.add_conditional_edges(
    "call_model",
    # After call_model finishes running, the next node(s) are scheduled
    # based on the output from route_model_output
    route_model_output,
)

# Add a normal edge from `tools` to `call_model`
# This creates a cycle: after using tools, we always return to the model
builder.add_edge("tools", "call_model")

# Compile the builder into an executable graph
graph = builder.compile(name="ReAct Agent")

"""This module creates a FastAPI server to serve the streaming chatbot.

The server has two endpoints:
- `/`: This endpoint serves the `index.html` file, which contains the
  front-end for the chatbot.
- `/stream`: This endpoint is the main entry point for the chatbot. It
  takes a user message as input, runs it through the graph, and streams
  the response back to the user.

The server uses the `FastAPI` library to create the web server and the
`uvicorn` library to run it. The `graph` module is used to create the
chatbot graph.

To run the server, you can use the following command:
```bash
uvicorn src.chatbot.server:app --reload
```
"""

import asyncio
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import HumanMessage

from src.chatbot.graph import graph

app = FastAPI()


@app.get("/")
async def get():
    """Serve the index.html file."""
    return HTMLResponse(
        Path(__file__).parent.joinpath("index.html").read_text()
    )


async def stream_graph(message: str):
    """Stream the graph's response to the user.

    Args:
        message (str): The user's message.
    """
    inputs = {"messages": [HumanMessage(content=message)]}
    async for output in graph.astream(inputs):
        for key, value in output.items():
            yield f"event: {key}\ndata: {value}\n\n"
        await asyncio.sleep(0)  # Give other tasks a chance to run


@app.post("/stream")
async def stream(message: str):
    """Stream the chatbot's response to the user.

    Args:
        message (str): The user's message.
    """
    return StreamingResponse(
        stream_graph(message),
        media_type="text/event-stream",
    )

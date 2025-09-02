"""This module provides custom integrations for various chat models.

It is designed to be extensible, allowing for the addition of new models
with minimal changes to the overall architecture.

This module includes functions to:
- Create instances of specific models (e.g., Qwen, Ollama, Gemini).
- List the supported models for each provider.
- A factory function (`create_chat_model`) that delegates to the appropriate
  model creation function based on the provider.

The goal is to abstract the details of model instantiation away from the main
agent logic, making it easier to switch between models and providers.
"""

import os
from typing import Any, List, Optional, Union

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI


def create_ollama_model(model_name: str, **kwargs: Any) -> ChatOllama:
    """Create an Ollama model with the proper configuration.

    This function initializes an Ollama model from the `langchain_community`
    library. It allows for easy integration with a local Ollama server.

    Args:
        model_name (str): The name of the Ollama model to use (e.g., 'gemma:7b').
        **kwargs (Any): Additional keyword arguments to pass to the model.

    Returns:
        ChatOllama: An instance of the configured Ollama model.
    """
    return ChatOllama(model=model_name, **kwargs)


def get_supported_ollama_models() -> List[str]:
    """Get a list of supported Ollama models.

    Returns:
        List[str]: A list of strings, where each string is the name of a
            supported Ollama model.
    """
    return ["gemma:12b"]


def create_gemini_model(
    model_name: str, api_key: Optional[str] = None, **kwargs: Any
) -> ChatGoogleGenerativeAI:
    """Create a Gemini model with the proper configuration.

    This function initializes a Gemini model from the `langchain_google_genai`
    library. It handles the configuration of the API key, allowing for
    seamless integration with the Google Generative AI service.

    Args:
        model_name (str): The name of the Gemini model to use (e.g., 'gemini-pro').
        api_key (Optional[str]): The Google API key. If not provided, it will
            be read from the `GOOGLE_API_KEY` environment variable.
        **kwargs (Any): Additional keyword arguments to pass to the model.

    Returns:
        ChatGoogleGenerativeAI: An instance of the configured Gemini model.
    """
    if api_key is None:
        api_key = os.getenv("GOOGLE_API_KEY")

    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, **kwargs)


def get_supported_gemini_models() -> List[str]:
    """Get a list of supported Gemini models.

    Returns:
        List[str]: A list of strings, where each string is the name of a
            supported Gemini model.
    """
    return ["gemini-pro", "gemini-1.5-pro-latest"]

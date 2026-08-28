"""
llm_service.py

Central service responsible for communicating with the LLM.

All components of the application (manual workflows and AI agent)
should use this module instead of making HTTP requests directly.
"""

import json
import requests

OLLAMA_URL = "http://localhost:11508/api/generate"


class LLMServiceError(Exception):
    """Raised when communication with the LLM fails."""
    pass


def generate_response(
    prompt: str,
    model_name: str,
    temperature: float = 0.0,
    expect_json: bool = False,
) -> str | dict:
    """
    Send a prompt to the LLM.

    Parameters
    ----------
    prompt : str
        Prompt sent to the model.
 
    model_name : str
        Name of the Ollama model.

    temperature : float
        Sampling temperature.

    expect_json : bool
        If True, attempts to parse the response as JSON.

    Returns
    -------
    str | dict
        Plain text or parsed JSON.

    Raises
    ------
    LLMServiceError
        If communication or parsing fails.
    """

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        text = response.json().get("response", "").strip()

        if expect_json:
            try:
                return json.loads(text)
            except json.JSONDecodeError as e:
                raise LLMServiceError(
                    f"Expected JSON but received:\n{text}"
                ) from e

        return text

    except requests.RequestException as e:
        raise LLMServiceError(
            f"Unable to communicate with the LLM: {e}"
        ) from e


def call_llm(
    prompt: str,
    model_name: str,
    temperature: float = 0.0,
    expect_json: bool = False,
):
    """
    Backward-compatible wrapper.
    """

    return generate_response(
        prompt=prompt,
        model_name=model_name,
        temperature=temperature,
        expect_json=expect_json,
    )
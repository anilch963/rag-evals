"""The only file that talks to an LLM provider.

The metrics depend on the small `LLM` protocol below, not on Claude. To use
another provider, write a class with the same two methods.
"""

from __future__ import annotations

from threading import Lock
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "claude-opus-5-5"

Schema = TypeVar("Schema", bound=BaseModel)


class LLMError(RuntimeError):
    """The model gave no usable output. This is NOT the same as a score of 0."""


class LLM(Protocol):
    def text(self, prompt: str, system: str) -> str: ...

    def structured(self, prompt: str, system: str, schema: type[Schema]) -> Schema: ...


class ClaudeLLM:
    """Claude through the official SDK.

    Credentials come from the environment: an `ant auth login` profile or
    ANTHROPIC_API_KEY.

    If the model declines a request we raise instead of falling back to another
    model: scores are only comparable when one single judge produced them all.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client=None):
        import anthropic  # imported here so Branches 01-02 don't need it

        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.calls = self.input_tokens = self.output_tokens = 0
        self._lock = Lock()

    def _request(self, prompt: str, system: str) -> dict:
        return {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": prompt}],
        }

    def _check(self, response) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
        if response.stop_reason != "end_turn":
            raise LLMError(f"{self.model} stopped early: {response.stop_reason}")

    def text(self, prompt: str, system: str) -> str:
        response = self.client.messages.create(**self._request(prompt, system))
        self._check(response)
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def structured(self, prompt: str, system: str, schema: type[Schema]) -> Schema:
        """The API constrains the reply to `schema`, so there is no JSON to scrape."""
        try:
            response = self.client.messages.parse(**self._request(prompt, system), output_format=schema)
        except ValidationError as e:  # e.g. the JSON was cut off at max_tokens
            raise LLMError(f"{self.model} returned output that does not match {schema.__name__}") from e
        self._check(response)
        return response.parsed_output

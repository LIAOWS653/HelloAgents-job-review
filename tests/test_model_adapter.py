from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from model_adapter import (
    STRUCTURED_MAX_RETRIES,
    STRUCTURED_MIN_TIMEOUT,
    HelloAgentsJsonClient,
    create_llm,
)


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.options_calls: list[dict[str, int]] = []

    def with_options(self, **kwargs: int) -> "FakeOpenAIClient":
        self.options_calls.append(kwargs)
        return self


class FakeLLM:
    instances: list["FakeLLM"] = []

    def __init__(
        self,
        *,
        temperature: float = 0.7,
        timeout: int | None = None,
        **kwargs: object,
    ) -> None:
        self.temperature = temperature
        self.timeout = timeout
        self.model = "fake-model"
        self._client = FakeOpenAIClient()
        self.instances.append(self)

    def invoke(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        return '{"ok": true}'


class ModelAdapterTimeoutTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeLLM.instances.clear()

    def test_structured_calls_floor_timeout_and_disable_retries(self) -> None:
        with patch.dict(os.environ, {"LLM_TIMEOUT": "60"}, clear=False), patch(
            "model_adapter.HelloAgentsLLM", FakeLLM
        ):
            llm = create_llm()
        assert isinstance(llm, FakeLLM)
        self.assertEqual(llm.timeout, STRUCTURED_MIN_TIMEOUT)
        self.assertEqual(
            llm._client.options_calls[-1], {"max_retries": STRUCTURED_MAX_RETRIES}
        )

    def test_larger_configured_timeout_is_honored(self) -> None:
        with patch.dict(os.environ, {"LLM_TIMEOUT": "600"}, clear=False), patch(
            "model_adapter.HelloAgentsLLM", FakeLLM
        ):
            llm = create_llm()
        assert isinstance(llm, FakeLLM)
        self.assertEqual(llm.timeout, 600)

    def test_invalid_timeout_falls_back_to_structured_floor(self) -> None:
        with patch.dict(os.environ, {"LLM_TIMEOUT": "not-a-number"}, clear=False), patch(
            "model_adapter.HelloAgentsLLM", FakeLLM
        ):
            llm = create_llm()
        assert isinstance(llm, FakeLLM)
        self.assertEqual(llm.timeout, STRUCTURED_MIN_TIMEOUT)

    def test_json_client_uses_structured_timeout(self) -> None:
        with patch.dict(os.environ, {"LLM_TIMEOUT": "60"}, clear=False), patch(
            "model_adapter.HelloAgentsLLM", FakeLLM
        ):
            client = HelloAgentsJsonClient()
            result = client.generate_json("system", "user")
        self.assertEqual(result, {"ok": True})
        assert isinstance(client._llm, FakeLLM)
        self.assertEqual(client._llm.timeout, STRUCTURED_MIN_TIMEOUT)
        self.assertEqual(
            client._llm._client.options_calls[-1],
            {"max_retries": STRUCTURED_MAX_RETRIES},
        )


if __name__ == "__main__":
    unittest.main()

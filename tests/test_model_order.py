"""Check the real SDK requests and fallback order against an offline transport."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from openai import OpenAI

from src.ai.summarizer import Summarizer
from src.runtime.config import iter_model_attempts


class ModelOrderTests(unittest.TestCase):
    routes = [
        ("modelscope", "deepseek-ai/DeepSeek-V4-Pro-0813"),
        ("deepseek", "deepseek-v4-pro"),
        ("modelscope", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
        ("deepseek", "deepseek-flash"),
    ]

    def setUp(self):
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))
        self.hosts = {"api-inference.modelscope.cn": "modelscope", "api.deepseek.com": "deepseek"}
        self.enterContext(patch.dict(os.environ, {
            "DASHSCOPE_API_KEY": "mock-modelscope",
            "DEEPSEEK_API_KEY": "mock-deepseek",
        }, clear=True))
        self.enterContext(patch("src.ai.summarizer.OpenAI", side_effect=self.client))
        self.calls = []
        self.statuses = []
        self.failure_message = "unavailable"

    def client(self, **kwargs):
        http = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.addCleanup(http.close)
        return OpenAI(http_client=http, **kwargs)

    def respond(self, request):
        provider = self.hosts[request.url.host]
        self.assertEqual(request.url.path, "/v1/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer mock-" + provider)
        self.calls.append((provider, json.loads(request.content)["model"]))
        status = self.statuses.pop(0)
        if status == 200:
            return httpx.Response(200, json={
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "notes"}}]
            })
        return httpx.Response(status, json={
            "error": {"message": "Invalid API key ****tail" if status == 401 else self.failure_message}
        })

    def test_success_stops_at_each_position(self):
        summarizer = Summarizer()
        for i, route in enumerate(self.routes):
            with self.subTest(route=route):
                self.calls.clear()
                self.statuses = [400, 503, 429][:i] + [200]
                self.assertEqual(summarizer.summarize("title", "text"), ("notes", "/".join(route)))
                self.assertEqual(self.calls, self.routes[:i + 1])

    def test_no_retries_and_no_partial_key_in_errors(self):
        self.statuses = [400, 401, 429, 401]
        with self.assertRaisesRegex(RuntimeError, "All LLM models failed") as error:
            Summarizer().summarize("title", "text")
        self.assertEqual(self.calls, self.routes)
        self.assertIn("HTTP 401", str(error.exception))
        self.assertNotIn("****tail", str(error.exception) + self.log.getvalue())

    def test_no_provider_skip_only_applies_to_one_model_in_the_current_run(self):
        self.failure_message = "Model id has no provider supported"
        self.statuses = [400, 200, 503, 200, 200]
        summarizer = Summarizer()
        summarizer.summarize("first", "text")
        summarizer.summarize("second", "text")
        Summarizer().summarize("next run", "text")
        self.assertEqual(self.calls, [self.routes[i] for i in (0, 1, 1, 2, 0)])

    def test_one_key_only(self):
        for missing, expected in (("DASHSCOPE_API_KEY", self.routes[1::2]),
                                  ("DEEPSEEK_API_KEY", self.routes[::2])):
            with self.subTest(missing=missing), patch.dict(os.environ, {missing: ""}):
                self.calls.clear()
                self.statuses = [400, 200]
                Summarizer().summarize("title", "text")
                self.assertEqual(self.calls, expected)

    def test_uneven_groups_and_ungrouped_providers(self):
        providers = [
            {"name": "a", "models": ["a1", "a2"], "fallback_group": "pair"},
            {"name": "b", "models": ["b1"], "fallback_group": "pair"},
            {"name": "c", "models": ["c1", "c2"]},
            {"name": "d", "models": ["d1"]},
        ]
        self.assertEqual([model for _, model in iter_model_attempts(providers)],
                         ["a1", "b1", "a2", "c1", "c2", "d1"])

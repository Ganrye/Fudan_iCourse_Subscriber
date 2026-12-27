import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from scripts import test_modelscope as probe


class ModelScopeProbeTests(unittest.TestCase):
    def invoke(self, status, body, *, base="", key="dummy"):
        env = {"DASHSCOPE_API_KEY": key, "DASHSCOPE_BASE_URL": base}
        output = io.StringIO()
        with (patch.dict(os.environ, env, clear=True),
              patch.object(probe.http.client, "HTTPSConnection") as connect,
              redirect_stdout(output), redirect_stderr(output)):
            connection = connect.return_value
            response = connection.getresponse.return_value
            response.status = status
            response.read.return_value = body.encode()
            code = probe.main()
        self.assertNotIn("dummy", output.getvalue())
        return code, output.getvalue(), connect

    def test_single_request_with_content(self):
        for base in ("", probe.BASE_URL, probe.BASE_URL + "/"):
            code, message, connect = self.invoke(
                200, '{"choices":[{"message":{"content":"OK"}}]}', base=base,
            )
            self.assertEqual(code, 0)
            self.assertIn("HTTP 200 content='OK'", message)
            connect.assert_called_once_with("api-inference.modelscope.cn", timeout=90)
            request = connect.return_value.request
            request.assert_called_once()
            self.assertEqual(request.call_args.args, ("POST", "/v1/chat/completions"))
            payload = json.loads(request.call_args.kwargs["body"])
            self.assertEqual(payload["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(len(payload["messages"]), 1)

    def test_no_request_with_missing_key_or_untrusted_endpoint(self):
        for base, key in (("", ""), ("https://example.invalid/v1", "dummy")):
            code, _, connect = self.invoke(200, "", base=base, key=key)
            self.assertEqual(code, 2)
            connect.assert_not_called()

    def test_no_retries_or_redirects_and_complete_redacted_diagnostics(self):
        for status, detail, label in (
            (400, "has no provider supported", "no_provider"),
            (429, "insufficient_quota", "quota_exhausted"),
            (403, "魔粒不足", "quota_exhausted"),
            (200, json.dumps({"error": "魔粒不足"}), "quota_exhausted"),
            (429, "Throttling.ServiceOverloaded: Too many requests.", "rate_limited"),
            (401, "Unauthorized", "authentication_or_permission"),
            (403, "Forbidden", "authentication_or_permission"),
            (307, "Redirect", "http_error"),
            (500, "Internal error", "http_error"),
            (200, '{"choices":[]}', "invalid_response"),
            (200, '{"choices":[{"message":{"content":" "}}]}', "empty_content"),
        ):
            with self.subTest(status=status, detail=detail):
                body = detail if status == 200 else detail + " dummy " + "x" * 1000 + " end"
                code, message, connect = self.invoke(status, body)
                self.assertEqual(code, 1)
                self.assertIn(f"HTTP {status} {label}", message)
                self.assertIn(repr(body.replace("dummy", "***")), message)
                connect.return_value.request.assert_called_once()

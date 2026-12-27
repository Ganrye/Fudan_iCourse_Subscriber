"""Exercise real lecture processing with synthetic transcripts and no network."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import APIStatusError

import main
from src.ai.summarizer import Summarizer
from src.data.database import Database


def completion(content):
    choice = SimpleNamespace(message=SimpleNamespace(content=content))
    return SimpleNamespace(choices=[choice])


class SummaryResultTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.addCleanup(self.db.conn.close)
        self.db.upsert_course("course", "title", "teacher")
        self.logs = io.StringIO()
        self.enterContext(redirect_stdout(self.logs))
        self.enterContext(redirect_stderr(self.logs))
        self.enterContext(patch.dict(os.environ, {"DASHSCOPE_API_KEY": "dummy"}, clear=True))
        self.enterContext(patch("src.pipeline.lecture_runner.PPTPipeline"))
        sdk = self.enterContext(patch("src.ai.summarizer.OpenAI"))
        self.create = sdk.return_value.chat.completions.create
        self.summarizer = Summarizer()
        self.assertEqual([p["name"] for p in self.summarizer.providers], ["modelscope"])
        # Keep these tests independent of the IDs and number of live models.
        self.summarizer.providers[0]["models"] = ["first", "second"]
        self.items = []

    def drive(self, *transcripts):
        lectures = []
        for i, text in enumerate(transcripts):
            self.db.insert_lecture(str(i), "course", str(i), "")
            self.db.update_transcript(str(i), text)
            lectures.append(("course", "title", {"sub_id": str(i)}))
        return main._drive_lectures(
            Mock(), self.db, Mock(), Mock(), self.summarizer, Mock(), lectures, self.items,
        )

    def test_partial_failure_keeps_transcript_and_later_success(self):
        response = Mock(status_code=400, text='{"message":"no provider supported dummy"}')
        error = APIStatusError("bad request", response=response, body=None)
        self.create.side_effect = [error, error, completion("notes")]
        self.assertEqual(self.drive("cached transcript", "next lecture"), 1)
        failed = self.db.get_lecture("0")
        self.assertIsNone(failed["processed_at"])
        self.assertEqual(failed["transcript"], "cached transcript")
        self.assertEqual(failed["error_stage"], "summarize")
        self.assertEqual(failed["error_count"], 1)
        self.assertIn('HTTP 400 - {"message":"no provider supported ***"}', failed["error_msg"])
        self.assertNotIn("dummy", failed["error_msg"] + self.logs.getvalue())
        self.assertEqual(self.db.get_lecture("1")["summary"], "notes")
        self.assertEqual([item["sub_id"] for item in self.items], ["1"])

    def test_whitespace_then_fallback_success_is_not_a_failure(self):
        self.create.side_effect = [completion("  "), completion("notes")]
        self.assertEqual(self.drive("transcript"), 0)
        self.assertEqual(self.db.get_lecture("0")["summary_model"], "modelscope/second")

    def test_exhausted_models_count_once_per_lecture(self):
        self.create.return_value = completion(None)
        self.assertEqual(self.drive("one", "two"), 2)
        self.assertEqual(self.create.call_count, 4)
        self.assertEqual(self.items, [])

    def test_failed_summary_write_is_retryable(self):
        self.create.return_value = completion("notes")
        with patch.object(self.db, "update_summary", side_effect=RuntimeError("write failed")):
            self.assertEqual(self.drive("cached transcript"), 1)
        self.assertIsNone(self.db.get_lecture("0")["processed_at"])
        self.assertEqual(self.db.get_lecture("0")["error_stage"], "summarize")
        self.assertEqual(self.items, [])

    def test_skipped_or_no_lectures(self):
        self.assertEqual(self.drive(), 0)
        self.assertEqual(self.drive("  "), 0)
        self.create.assert_not_called()

    def test_exit_locally_and_export_count_for_post_deploy_check(self):
        with patch.object(main, "run", return_value=2) as run, tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as exit_info:
                main.main()
            self.assertEqual(exit_info.exception.code, 1)
            output = Path(d, "output")
            os.environ["GITHUB_OUTPUT"] = str(output)
            main.main()
            self.assertEqual(output.read_text(), "summary_failures=2\n")
            run.return_value = 0
            main.main()
            self.assertTrue(output.read_text().endswith("summary_failures=0\n"))

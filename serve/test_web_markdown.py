# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The chat's Markdown and the encodings of an attached text file (serve/web/app.js), run in Node
(serve/test_web_markdown.js), and what the page does with an answer the length limit cut."""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).parent / "web" / "app.js"


class InNode(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_markdown_and_encodings(self):
        r = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("test_web_markdown.js"))],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class LengthLimit(unittest.TestCase):
    def test_a_cut_or_empty_answer_sends_no_waiting_message(self):
        app = APP.read_text(encoding="utf-8")
        self.assertIn("settlePending(cut, !m.stopped && !m.error && !tooLong && !empty);", app)
        self.assertIn("if (q.length && (!m.error || m.stopped) && !tooLong && !empty) q.go =", app)


if __name__ == "__main__":
    unittest.main()

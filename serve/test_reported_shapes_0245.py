# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/test_reported_shapes_0245.py - the serve fixes taken from Strata 0.2.45: a failed tool call written after text
on the same line (40caa7f12), a parameter written into the function's name (e7e5c9a9a), a video in the newest message
(e7e5c9a9a) and a cached picture whose file is gone (48344a5b4).  No GPU, no pack.

    python -m unittest serve.test_reported_shapes_0245 -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import VIDEO_NOTE, OutputParser, openai_to_messages  # noqa: E402
from serve.server import ToolMarkupHold, Vision, dead_markup_tail  # noqa: E402

TOOLS = [{"name": n, "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
         for n in ("read_file", "exec_command")]
STEPS = (0, 1, 3, 7)


def call(name: str) -> str:
    return f"<tool_call>\n<function={name}>\n<parameter=cmd>\nx\n</parameter>\n</function>\n</tool_call>"


def feed(raw: str, step: int):
    """-> (the events sent, the hold) once the parser and the hold read `raw`, `step` characters at a time."""
    p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, recover=True, declared_only=True)
    hold, out = ToolMarkupHold(True), []
    w = step or len(raw)
    for i in range(0, len(raw), w):
        out += hold.push(p.feed(raw[i:i + w]))
    return out + hold.push(p.finish("stop")), hold


class CallAfterText(unittest.TestCase):
    """Qwen4's template writes a call right after the text, with no line break."""

    def check(self, raw: str, sent: str, dead: str | None):
        for step in STEPS:
            with self.subTest(raw=raw, step=step):
                out, hold = feed(raw, step)
                text = "".join(e.text or "" for e in out if e.kind == "content")
                got = hold.dead()
                self.assertEqual(got[1] if hold.held and got else None, dead)
                if dead:
                    self.assertEqual(text, sent)
                self.assertEqual(text + hold.text, raw)              # nothing is lost either way

    def test_a_failed_call_is_held(self):
        self.check("確認します。" + call("open_file"), "確認します。", "unreadable")
        self.check("Let me look." + call("open_file"), "Let me look.", "unreadable")
        self.check("Look.<tool_call>\n<function=op", "Look.", "cut_off")
        self.check('Look.<tool_call>\n{"name": "open_file", "arguments": {}}\n</tool_call>', "Look.", "unreadable")
        self.check("A <tool_call> tag. Now:" + call("open_file"), "A <tool_call> tag. Now:", "unreadable")

    def test_prose_and_code_are_sent(self):
        for raw in ("The model emits <tool_call> and then a name.", "The tag is <tool_call>",
                    "Use `<tool_call><function=x>` here.", "```\nfoo<tool_call>\n<function=x>\n</tool_call>\n```\nok",
                    "Look." + call("open_file") + "\nmore text"):
            self.check(raw, raw, None)

    def test_the_tail_of_a_whole_reply(self):
        self.assertEqual(dead_markup_tail("Look." + call("open_file")), (5, "unreadable"))
        self.assertIsNone(dead_markup_tail("The tag is <tool_call>"))
        self.assertIsNone(dead_markup_tail("Write `<tool_call><function=x>`"))


class ParameterInTheName(unittest.TestCase):
    def test_the_declared_name_before_the_equals_sign(self):
        for step in STEPS:
            with self.subTest(step=step):
                out, _ = feed("Look." + call("exec_command=cmd"), step)
                self.assertEqual([e.call.name for e in out if e.kind == "tool_call"], ["exec_command"])

    def test_other_names_stay_text(self):
        out, hold = feed("Look." + call("exec=cmd"), 0)
        self.assertFalse([e for e in out if e.kind == "tool_call"])
        self.assertTrue(hold.held)

    def test_a_namespace_member_wins(self):
        p = OutputParser(tools=[{"name": "ns.member"}, {"name": "ns"}])
        self.assertEqual(p.aliases.get("ns=member"), "ns.member")
        self.assertEqual(p.aliases.get("ns=other"), "ns")
        self.assertNotIn("other=ns", p.aliases)
        self.assertEqual(p.aliases.get("other", "other"), "other")


class Video(unittest.TestCase):
    CLIP = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}

    def test_in_the_newest_message_it_is_an_error(self):
        with self.assertRaisesRegex(ValueError, r"messages\[0\].content\[1\]: video_url is not supported"):
            openai_to_messages({"messages": [{"role": "user", "content": [{"type": "text", "text": "?"}, self.CLIP]}]})

    def test_in_an_older_one_a_note_stands_for_it(self):
        messages = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "What is this?"}, self.CLIP]},
            {"role": "assistant", "content": "A clip."}, {"role": "user", "content": "Thanks"}]})[0]
        self.assertIn(VIDEO_NOTE, str(messages[0]["content"]))
        self.assertIn("What is this?", str(messages[0]["content"]))


class PictureFileGone(unittest.TestCase):
    def test_the_entry_and_its_handles_are_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            v = Vision.__new__(Vision)
            path = Path(d) / "a.sve"
            path.write_bytes(b"x")
            v.dir, v.cache = Path(d), {"k": (path, 4)}
            v._media_handles, v._path_handles = {"k": "h"}, {str(path): "h"}   # EngineVision's
            self.assertTrue(v._splice_hit("k", "a", "cpu"))
            path.unlink()
            self.assertFalse(v._splice_hit("k", "a", "cpu"))
            self.assertEqual((v.cache, v._media_handles, v._path_handles), ({}, {}, {}))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A turn whose picture the server could not read goes back to the message box (upstream 2ab986f25, issue #8447).

The server answers 400 "the image could not be read" for a picture it cannot decode.  The page used to keep that turn,
so every later request carried the same picture and failed too.  Now the turn just sent leaves the chat and its text,
pictures and files go back to the message box, with a toast that says what to do.

serve/web/app.js's own generateReply and returnToComposer run here in Node, with the page's other helpers stood in
for by a scope that answers every name it does not set with a function that does nothing."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def function_source(text: str, head: str) -> str:
    """One top-level function of a browser script, by its opening line to its closing brace in column 0."""
    start = text.index(head)
    return text[start:text.index("\n}\n", start) + 3]


RUN = r"""
const user = {role: "user", text: "keep this question", images: CASE.images, files: [], time: 3};
const scope = {
  messages: [{role: "user", text: "earlier question", time: 1}, {role: "assistant", text: "earlier answer", time: 2},
             user],
  chat: null, chatId: null, busy: null, imageMarks: null, attachments: [], replies: new Map(),
  health: {model: "m"}, settings: {}, mcpInfo: {tools: 0}, toasts: [],
  input: {value: "", style: {}},
  $: (id) => id === "input" ? scope.input : {value: "", style: {}, querySelector: () => null},
  fetch: async () => ({ok: false, status: CASE.status, json: async () => ({error: {message: CASE.message}})}),
  tr: (key, english) => key,
  toast: (kind, title, text) => scope.toasts.push([kind, title, text]),
  keepToolCopies: async () => false,
  performance: {now: () => 0},
};
const handler = {
  has: (t, k) => k in t || !(k in globalThis),
  get: (t, k) => k in t ? t[k] : (k in globalThis ? globalThis[k] : () => undefined),
  set: (t, k, v) => { t[k] = v; return true; },
};
const make = new Function("scope", "with (scope) { return [" + GENERATE + ", " + COMPOSER + "]; }");
const [generateReply, returnToComposer] = make(new Proxy(scope, handler));
scope.returnToComposer = returnToComposer;
generateReply({image: false, user: CASE.withUser ? user : undefined}).then(() => {
  const last = scope.messages[scope.messages.length - 1];
  console.log(JSON.stringify({texts: scope.messages.map((m) => `${m.role[0]}:${m.text}`), error: last.error || null,
                              input: scope.input.value, attachments: scope.attachments.length, toasts: scope.toasts}));
});
"""


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class UnreadablePicture(unittest.TestCase):
    def run_case(self, **case):
        text = (WEB / "app.js").read_text(encoding="utf-8")
        script = (f"const CASE = {json.dumps(case)};\n"
                  f"const GENERATE = {json.dumps(function_source(text, 'async function generateReply('))};\n"
                  f"const COMPOSER = {json.dumps(function_source(text, 'function returnToComposer('))};\n" + RUN)
        done = subprocess.run([NODE or "node", "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    PICTURE = [{"name": "broken.png", "url": "data:image/png;base64,AAAA"}]
    UNREADABLE = "the image could not be read (cannot identify image file)"

    def test_the_turn_goes_back_to_the_message_box(self):
        got = self.run_case(images=self.PICTURE, status=400, message=self.UNREADABLE, withUser=True)
        self.assertEqual(got["texts"], ["u:earlier question", "a:earlier answer"],
                         "the rejected turn is out of the chat")
        self.assertEqual(got["input"], "keep this question")
        self.assertEqual(got["attachments"], 1, "the picture is back among the attachments, to be removed")
        self.assertEqual(got["toasts"], [["error", "toast.requestFailed", "toast.pictureDraft"]])

    def test_other_failures_stay_in_the_chat_as_before(self):
        for case in ({"images": [], "status": 400, "message": self.UNREADABLE, "withUser": True},          # no picture
                     {"images": self.PICTURE, "status": 400, "message": "the prompt exceeds the context window",
                      "withUser": True},
                     {"images": self.PICTURE, "status": 500, "message": self.UNREADABLE, "withUser": True},
                     {"images": self.PICTURE, "status": 400, "message": self.UNREADABLE, "withUser": False}):  # a retry
            with self.subTest(case=case):
                got = self.run_case(**case)
                self.assertEqual(got["texts"][:3], ["u:earlier question", "a:earlier answer", "u:keep this question"])
                self.assertEqual(got["error"], case["message"])
                self.assertEqual((got["input"], got["attachments"]), ("", 0))
                self.assertEqual(got["toasts"], [["error", "toast.requestFailed", case["message"]]])


if __name__ == "__main__":
    unittest.main()

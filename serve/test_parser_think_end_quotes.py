# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""#5605 / #6218: whether a `</think>` right after a quote ends the thinking or is the model quoting its own tag.
- #5605: a quote that CLOSES a sentence (`said "Reply with the number only."</think>2`) does not open a quotation the
tag is in: the thinking ends there
  (the answer was kept as reasoning, so it came back empty).  The same holds when the answer opens with that quote:
  Qwen4 ended `KEY = "x"` and answered `"x"`.  #8084: a backtick that closes the line's inline code (`` `f();` ``) or a
  fence ends the thinking too.
- #6218: a tag on its own line inside a backtick span the model opened and closes after it (`the marker `, line break,
tag, line break, backtick) is quoted.
- the pinned cases stay: `returns "</think>\\n\\n2"`, `` `</think>` ``, `'</think>'`, `("</think>...` are quotes;
`plan</think>answer` and a tag followed by a line break end it.

    python -m unittest serve.test_parser_think_end_quotes
"""
import unittest

from serve.frontend import OutputParser

END = "</" + "think>"


def split(text, step):
    p = OutputParser(thinking=True)
    ev = []
    for k in range(0, max(len(text), 1), step):
        ev += p.feed(text[k:k + step])
    ev += p.finish()
    return {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}


class ThinkEndQuotes(unittest.TestCase):
    def check(self, text, reasoning, content):
        for step in (1, 2, 7, 100000):
            self.assertEqual(split(text, step), {"reasoning": reasoning, "content": content}, (text, step))

    def test_a_closing_quote_before_the_end_5605(self):
        self.check('The user said "Reply with the number only."' + END + "2",
                   'The user said "Reply with the number only."', "2")
        self.check("It is `x`" + END + "answer", "It is `x`", "answer")
        self.check("she said 'go.'" + END + "ok", "she said 'go.'", "ok")

    def test_an_answer_that_opens_with_the_quote_the_reasoning_closed(self):
        self.check('KEY = "_keep"' + END + '"_keep"', 'KEY = "_keep"', '"_keep"')
        self.check("It is `x`" + END + "`x`", "It is `x`", "`x`")
        code = "```python\ndef f():\n    return 1\n```"
        self.check(code + END + "```python\ndef f(): pass\n```", code, "```python\ndef f(): pass\n```")
        self.check("use ``" + END + "`` here\n" + END + "\n\nok", "use ``" + END + "`` here\n", "ok")
        # the value ends in `:` or `=`, which before a quote would mean an opening one: the line's second quote closes
        self.check('HEADER = "x-billing-header:"' + END + "`x-billing-header:`", 'HEADER = "x-billing-header:"',
                   "`x-billing-header:`")
        self.check('START = "<parameter="' + END + '"<parameter="', 'START = "<parameter="', '"<parameter="')

    def test_a_backtick_that_closes_inline_code_or_a_fence_8084(self):
        self.check("delete `this.sound.tearOff();`" + END + "now `GameEngine`", "delete `this.sound.tearOff();`",
                   "now `GameEngine`")
        code = "```js\nf();\n```"
        self.check(code + END + "`onModalAction` gets a branch", code, "`onModalAction` gets a branch")
        # a stray backtick earlier on the line does not turn the one that quotes the tag into a closing one
        self.check("use `run then `" + END + "` and on\n" + END + "\n\nok", "use `run then `" + END + "` and on\n",
                   "ok")

    def test_a_stray_think_end_token_without_thinking_is_dropped(self):
        def run(*pieces):
            p = OutputParser(thinking=False)
            ev = [e for x in pieces for e in p.feed_token(x, think_end=x == END)] + p.finish("stop")
            return "".join(e.text for e in ev if e.kind == "content")

        self.assertEqual(run(END, "\n\n", "Sunny."), "Sunny.")
        self.assertEqual(run("Sunny.\n", END, "Warm."), "Sunny.\nWarm.")
        self.assertEqual(run("the `", END, "` tag"), "the `" + END + "` tag")        # named in the answer's text
        p = OutputParser(thinking=False)
        ev = p.feed("\n" + END + "x") + p.finish("stop")                    # ordinary tokens: the text as it is
        self.assertEqual("".join(e.text for e in ev), "\n" + END + "x")
        # a stray token inside a line stays, and a tag quoted later stays too
        code = "\n\nWrite it as:\n```\n" + END + "\n```\nDone."
        p = OutputParser(thinking=False)
        ev = p.feed("Sure.") + p.feed_token(END, think_end=True) + p.feed(code) + p.finish("stop")
        self.assertEqual("".join(e.text for e in ev), "Sure." + END + code)

    def test_a_string_prefix_opens_a_quote_and_an_escaped_quote_closes_none(self):
        for text in ('match r"' + END + '" there\n', "(b'" + END + "' too)\n", 'say \\"x "' + END + '" now\n'):
            self.check(text + END + "\n\nok", text, "ok")
        for text in ('x = ""', 'PATH = "use r"', 'a "b\\"c"'):
            self.check(text + END + "ok", text, "ok")

    def test_a_code_block_right_behind_the_tag_is_the_answer(self):
        """upstream 046799b28: the thinking ends in a stray backtick, an opening quote or inline code of another form,
        and the answer is a code block written right behind the tag."""
        f3 = "`" * 3
        code = f3 + "python\ndef f(): pass\n" + f3
        for text in ("Note: check `foo\n", "Use `foo `", "Use `` `foo` ``", f3 + "python\n# note `a:`", 'Output: "'):
            answer = ("\n" if text.endswith("\n") else "") + code
            with self.subTest(text=text):
                self.check(text + END + answer, text, code)
                self.check_every_split(text + END + answer, text, code)
        self.check("Use `` `foo` ``" + END + "Answer.", "Use `` `foo` ``", "Answer.")

    def test_a_quoted_tag_in_a_quote_in_brackets_or_in_a_text_without_spaces(self):
        """The rules above read these as the end (upstream v0.2.42 as well): the rest of the thinking came out as the
        answer."""
        for text in ('User asks: "`' + END + '` means', "ユーザーは`" + END + "`の意味を聞いている", "タグ「`" + END + "`」は",
                     "「" + END + "」というタグ", "用户问`" + END + "`是什么", '質問は"' + END + '"について', "“" + END + "” means",
                     "the tag (" + END + ") closes", "**`" + END + "`** closes", "`<think>`と`" + END + "`の組",
                     "`<think>`/`" + END + "` pair", "`<think>..." + END + "` pairs", "<think>/" + END + " pair",
                     "次の文:「モデルは" + END + "を書いてから答える」"):
            with self.subTest(text=text):
                self.check(text + ".\nDone.\n" + END + "\n\nok", text + ".\nDone.\n", "ok")
                self.check_every_split(text + "\n" + END + "\n\nok", text + "\n", "ok")
        for text, answer in (("答えは「はい」", "「はい」です"), ("答えは`9.9`", "`9.9`"), ('なので"Tokyo"', '"Tokyo"'),
                             ('he said "foo\nbar."', '"foo"'), ("値は「`x`」", "`x`"), ("**`x`**", "**`x`**")):
            with self.subTest(text=text):
                self.check(text + END + answer, text, answer)

    def test_the_models_own_think_end_token_ends_the_thinking(self):
        """upstream 046799b28: Qwen4's `</think>` is a token of its own.  The tag spelt in ordinary tokens is a quote
        where the text says so; the token ends the thinking after an open quote or backtick as well."""
        for tail, answer in (('" and draft `foo', "```python\nprint(1)\n```"), (' and the marker "', "ok go"),
                             (" in `", "x` more")):
            p = OutputParser(thinking=True)
            ev = p.feed_token('Quote: "') + p.feed_token(END) + p.feed_token(tail)
            self.assertEqual(p.state, "reasoning")
            ev += p.feed_token(END, think_end=True)
            self.assertEqual(p.state, "content")
            ev += p.feed_token(answer) + p.finish("stop")
            got = {k: "".join(e.text for e in ev if e.kind == k) for k in ("reasoning", "content")}
            self.assertEqual(got, {"reasoning": 'Quote: "' + END + tail, "content": answer})

    def test_a_model_with_a_token_of_its_own_ends_the_thinking_with_nothing_else(self):
        call = ("<tool_call>\n<function=edit>\n<parameter=filePath>\na" + END + "b\n</parameter>\n</function>\n"
                "</tool_call>")
        for text in ("splits on " + END + "\n", END + "\n\n", 'x"' + END + '"y', "```\n" + END + "\n```\n",
                     "in " + call[:60], "say <tool_call>" + END):
            for step in (1, 100000):
                with self.subTest(text=text, step=step):
                    p = OutputParser(thinking=True, tools=[{"name": "edit", "parameters": {"properties": {
                        "filePath": {"type": "string"}}}}], recover=True)
                    p.own_think_end = True
                    ev = [e for k in range(0, len(text), step) for e in p.feed(text[k:k + step])]
                    ev += p.feed_token(END, think_end=True) + p.feed("\n\n" + END + "\nok") + p.finish("stop")
                    got = {k: "".join(e.text for e in ev if e.kind == k) for k in ("reasoning", "content")}
                    self.assertEqual(got, {"reasoning": text, "content": END + "\nok"})
        p = OutputParser(thinking=True, tools=[{"name": "edit", "parameters": {"properties": {
            "filePath": {"type": "string"}}}}], recover=True)
        p.own_think_end = True
        ev = p.feed("do it\n" + call + "\n") + p.feed_token(END, think_end=True) + p.finish("stop")
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"filePath": "a" + END + "b"}])

    def test_the_end_after_a_quote_and_a_line_break_still_ends(self):
        self.check('she said "yes"' + END + "\n\nanswer", 'she said "yes"', "answer")

    def test_an_opening_quote_before_the_tag_is_still_a_quote(self):
        for before in ('it returns "', "split it on '", "call `", 'text = ("'):
            text = "plan " + before + END + 'x" and on\n' + END + "\n\nanswer"
            self.check(text, "plan " + before + END + 'x" and on\n', "answer")

    def test_the_tag_on_its_own_line_inside_a_backtick_span_6218(self):
        self.check("the marker `\n" + END + "\n\n` appears once\n" + END + "\n\nanswer",
                   "the marker `\n" + END + "\n\n` appears once\n", "answer")

    def test_a_backtick_answer_after_a_real_end_is_not_taken_for_a_quote(self):
        self.check("used `x`\n" + END + "\n\n`code` block", "used `x`\n", "`code` block")
        self.check("plan\n" + END + "\n\n`code` block", "plan\n", "`code` block")

    def test_a_closed_code_fence_glued_to_the_tag_ends_the_thinking_empty0229(self):
        """GSQ-RCO-IQ3_XXS writes a draft code block in the thinking and ends it with the fence and the tag in one
        piece; the answer follows at once.  The pair rule took the tag for a quote between two backtick runs: the whole
        turn stayed reasoning and the reply was empty (16 of 60)."""
        fence = "`" * 3
        draft = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        answer = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        self.check(draft + END + answer, draft, answer)
        self.check("Simple.\n" + draft + END + "\n\n" + answer, "Simple.\n" + draft, answer)
        self.check(draft + END + "x", draft, "x")
        self.check("code: " + fence + END + "ok", "code: " + fence, "ok")

    def test_a_fence_glued_tag_at_the_end_of_the_turn_is_still_the_end(self):
        fence = "`" * 3
        self.check(fence + "python\nx\n" + fence + END, fence + "python\nx\n" + fence, "")

    def check_every_split(self, text, reasoning, content):
        """The text fed in two pieces cut at every position (the tag and the fence cut in the middle included), and
        one character at a time."""
        want = {"reasoning": reasoning, "content": content}
        for k in range(len(text) + 1):
            p = OutputParser(thinking=True)
            ev = p.feed(text[:k]) + p.feed(text[k:]) + p.finish()
            got = {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}
            self.assertEqual(got, want, (text, k))

    def test_the_fence_forms_at_every_split_empty0229(self):
        f3, f4 = "`" * 3, "`" * 4
        body = "python\ndef f(n):\n    return n > 1\n"
        for text, reasoning, content in (
                (f3 + body + f3 + END + f3 + body + f3, f3 + body + f3, f3 + body + f3),   # the 16 empty turns' form
                (f3 + body + f3 + END + "\n\n" + f3 + body + f3, f3 + body + f3, f3 + body + f3),
                # on its own line: always ended it
                (f3 + body + f3 + "\n" + END + "\n" + f3 + body + f3, f3 + body + f3 + "\n", f3 + body + f3),
                (f3 + body + f4 + END + "ok", f3 + body + f4, "ok"),                         # four backticks
                ("x " + f3 + END + "ok", "x " + f3, "ok")):
            with self.subTest(text=text[:30]):
                self.check_every_split(text, reasoning, content)
                self.check(text, reasoning, content)

    def test_a_prose_quote_of_the_tag_stays_reasoning_empty0229(self):
        quote = "the closing tag `" + END + "` ends the thinking"
        for tail in ("", " and I keep going.\n"):
            text = quote + tail + END + "\n\nanswer"
            with self.subTest(tail=tail):
                self.check_every_split(text, quote + tail, "answer")
                self.check(text, quote + tail, "answer")

    def test_one_backtick_before_the_tag_is_still_a_quote(self):
        text = "plan call `" + END + "x` and on\n" + END + "\n\nanswer"
        self.check(text, "plan call `" + END + "x` and on\n", "answer")

    def test_no_quote_at_all(self):
        self.check("plan" + END + "answer", "plan", "answer")
        self.check("Simple.\n" + END + "\n\n2", "Simple.\n", "2")

    # upstream PR #10195 (AMV007): a call glued to the tag after a closing backtick
    CALL = "<tool_call>\n<function=edit>\n<parameter=filePath>\nf.js\n</parameter>\n</function>\n</tool_call>"
    TOOLS = [{"name": "edit", "parameters": {"properties": {"filePath": {"type": "string"}}}}]

    def run_calls(self, text, step, tools=None, recover=True):
        p = OutputParser(thinking=True, tools=self.TOOLS if tools is None else tools, stream_tools=True,
                         recover=recover)
        ev = []
        for k in range(0, len(text), step):
            ev += p.feed(text[k:k + step])
        ev += p.finish("stop")
        return ev, p

    def test_a_call_glued_to_the_tag_after_a_backtick_ends_the_thinking(self):
        """The model ended its reasoning with an inline code span and put the call straight after the tag on the same
        line: ``plan `var p = fract(uv) * TAU - 250.0;`</think><tool_call>...``; the heuristic took the tag for a quote
        and both edits stayed in the reasoning, so the turn ended with no tool calls at all.  (The PR's own test.)"""
        text = "plan `var p = fract(uv) * TAU - 250.0;`" + END + self.CALL + self.CALL
        for step in (1, 2, 7, 100000):
            ev, p = self.run_calls(text, step)
            self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit", "edit"], step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"),
                             "plan `var p = fract(uv) * TAU - 250.0;`", step)
            self.assertEqual((p.rescued, p.refused), (0, 0), step)

    def test_the_glued_call_after_other_quotes_and_without_recovery(self):
        for before in ('She said "go."', "it is 'x'", "a `b`", "the `x = 1;`"):
            text = "plan " + before + END + self.CALL
            for step in (1, 2, 7, 100000):
                for recover in (True, False):
                    ev, _ = self.run_calls(text, step, recover=recover)
                    self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit"],
                                     (before, step, recover))
                    self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "plan " + before,
                                     (before, step))

    def test_the_glued_call_after_a_code_fence(self):
        text = "draft:\n```js\nvar p = 1;\n```" + END + self.CALL
        for step in (1, 2, 7, 100000):
            ev, _ = self.run_calls(text, step)
            self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit"], step)

    def test_a_quoted_tag_before_a_tool_call_tag_that_is_text_stays_a_quote(self):
        # the tag after an opening quote and a `<tool_call>` that no call follows: a quotation of the model's own
        # format, as before the PR
        text = 'the model writes "' + END + '<tool_call>" and then a block\n' + END + "\n\nanswer"
        for step in (1, 2, 7, 100000):
            ev, _ = self.run_calls(text, step)
            self.assertEqual([e.kind for e in ev if e.kind == "tool_call"], [], step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "answer", step)

    def test_the_models_own_token_ends_a_thinking_with_an_opener_still_arriving(self):
        for text in ("The wrong form:<tool_call>```", 'the form\n<tool_call>``` "', "see\n<function=ed", "a <toolca",
                     'x\n<tool_call>\n<function=tools>\n"', "plain <function=", "quoted `" + END):
            for step in (1, 100000):
                with self.subTest(text=text, step=step):
                    p = OutputParser(thinking=True, tools=self.TOOLS, recover=True)
                    ev = [e for k in range(0, len(text), step) for e in p.feed_token(text[k:k + step])]
                    ev += p.feed_token(END, think_end=True)
                    self.assertEqual(p.state, "content")
                    ev += p.feed_token("The answer is 42.") + p.finish("stop")
                    got = {k: "".join(e.text for e in ev if e.kind == k) for k in ("reasoning", "content")}
                    self.assertEqual(got, {"reasoning": text, "content": "The answer is 42."})
        p = OutputParser(thinking=True, tools=self.TOOLS, recover=True)          # a whole call before it stays a call
        ev = p.feed("edit it\n" + self.CALL.strip() + "\n") + p.feed_token(END, think_end=True) + p.finish("stop")
        self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["edit"])

    def test_a_partial_opener_after_the_tag_is_held_until_it_is_known(self):
        # the text ends inside `<tool_ca` after a quote: no event for it before the next characters
        p = OutputParser(thinking=True, tools=self.TOOLS, recover=True)
        ev = p.feed("plan `x`" + END + "<tool_ca")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "plan `x`")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "")

    def test_without_declared_tools_nothing_changes(self):
        # an opening quote before the tag; a closed span (`x;`) there would end the thinking
        text = "plan `" + END + "<tool_call>"
        for step in (1, 7, 100000):
            self.assertEqual(split(text, step), {"reasoning": "plan `" + END + "<tool_call>", "content": ""}, step)


if __name__ == "__main__":
    unittest.main()

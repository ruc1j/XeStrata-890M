# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""script_guard "auto": which language the first tokens of an answer arm the guard for, where the answer opens with a
Markdown heading longer than the probe's window (the original XeStrata's 56d642639).

    python -m unittest serve.test_script_guard_auto
"""
import unittest

from serve.script_guard import AUTO_PROBE_MAX_IDS, AutoState


def watch(text, size=2):
    """The state after `text` arrived `size` characters a token, and the tokens it took to decide."""
    auto = AutoState({})
    for k in range(0, len(text), size):
        auto.observe(True, [text[k:k + size]])
        if auto.state != "pending":
            return auto.state, auto.lang, k // size + 1
    return auto.state, auto.lang, None


HEADING = "# " + "自転車が倒れずに走り続けられる理由と、その仕組みを支える力のはたらき" * 2
BODY = "\n\n自転車は、進んでいる間、ハンドルのわずかな動きで重心を支え直しています。"


class AutoProbe(unittest.TestCase):
    def test_a_long_first_heading_leaves_the_body_its_window(self):
        self.assertGreater(len(HEADING) // 2, AUTO_PROBE_MAX_IDS)
        state, lang, _ = watch(HEADING + BODY)
        self.assertEqual((state, lang), ("armed", "ja"))

    def test_a_reply_that_is_one_heading_is_judged_by_it(self):
        state, lang, took = watch(HEADING * 3)
        self.assertEqual((state, lang, took), ("armed", "ja", 3 * AUTO_PROBE_MAX_IDS))

    def test_a_plain_answer_and_code_are_judged_as_before(self):
        self.assertEqual(watch(BODY.strip())[:2], ("armed", "ja"))
        state, lang, took = watch("```python\n" + "x = 1\n" * 40 + "```\n")
        self.assertEqual((state, lang, took), ("off", None, AUTO_PROBE_MAX_IDS))


if __name__ == "__main__":
    unittest.main()

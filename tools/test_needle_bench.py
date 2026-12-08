# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/needle_bench.py's placement by tokens from the end (cut_for_tail), with a counter of words standing in for
the server's; run python -m unittest discover -s tools -p test_needle_bench.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import needle_bench as N  # noqa: E402


def words(s: str) -> int:
    return len(s.split())


class CutForTail(unittest.TestCase):
    TEXT = " ".join(f"w{i}" for i in range(500))

    def test_the_tail_has_the_tokens_asked_for(self):
        for want in (1, 2, 17, 250, 499, 500):
            cut, got = N.cut_for_tail(self.TEXT, want, words)
            self.assertEqual(got, want)
            self.assertEqual(words(self.TEXT[cut:]), want)
            # the last such cut: one character further and the tail is a token shorter
            self.assertLess(words(self.TEXT[cut + 1:]), want)

    def test_a_counter_with_a_constant_part(self):
        # the server counts the question and the chat template with the tail
        cut, got = N.cut_for_tail(self.TEXT, 40 + 9, lambda tail: words(tail) + 9)
        self.assertEqual(got, 49)
        self.assertEqual(words(self.TEXT[cut:]), 40)

    def test_a_text_too_short_is_cut_at_its_start(self):
        self.assertEqual(N.cut_for_tail(self.TEXT, 501, words), (0, 500))

    def test_the_counter_is_asked_few_times(self):
        calls = []

        def count(tail):
            calls.append(1)
            return words(tail)

        N.cut_for_tail(self.TEXT, 123, count)
        self.assertLess(len(calls), 20)   # halving over 2,390 characters


if __name__ == "__main__":
    unittest.main()

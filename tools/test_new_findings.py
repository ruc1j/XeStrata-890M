# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/lint/new_findings.py: a finding that only moved is not new, in every lint's line format."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "lint"))
import new_findings as NF  # noqa: E402


def counts(text: str):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(text + "\n")
    try:
        return NF.findings(f.name)
    finally:
        Path(f.name).unlink()


class MovedFindings(unittest.TestCase):
    def test_a_finding_that_only_moved_is_the_same(self):
        for before, after in (
                ("src/x.cpp:10:5: error: use of a signed integer operand [bugprone-signed-bitwise]",
                 "src/x.cpp:13:5: error: use of a signed integer operand [bugprone-signed-bitwise]"),
                ('CMakeLists.txt:2240,12: [C0103] Invalid argument name "_gu"',     # cmake-lint: line,column
                 'CMakeLists.txt:2243,12: [C0103] Invalid argument name "_gu"'),
                ("tools/a.py:3:1: E302 expected 2 blank lines, found 1",
                 "tools/a.py:9:1: E302 expected 2 blank lines, found 1"),
                ("README.md:12: MD029 Ordered list item prefix", "README.md:40: MD029 Ordered list item prefix")):
            self.assertEqual(counts(before), counts(after), before)

    def test_another_finding_is_new(self):
        self.assertNotEqual(counts('CMakeLists.txt:2240,12: [C0103] Invalid argument name "_gu"'),
                            counts('CMakeLists.txt:2240,12: [C0103] Invalid argument name "_dn"'))


if __name__ == "__main__":
    unittest.main()

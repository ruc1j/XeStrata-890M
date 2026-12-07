# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Tests for the draft layer's download on a slow line (upstream 0011cf3d3's, the parts XeStrata takes): the progress
line moves while a range is still coming and never says 100% before the last byte, a try that fails takes its bytes
back, a range is sized by its tensor, and a fetch that gets no byte says so (it does not give up: XeStrata's setup
needs the layer).  No GPU, no download.

    python -m unittest tools.test_mtp_fetch_slow
"""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import mtp_fetch as M  # noqa: E402
import test_mtp_fetch as base  # noqa: E402


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class Chunks(unittest.TestCase):
    def test_a_connection_gets_about_one_range(self):
        mib = 1 << 20
        self.assertEqual(M.pick_chunk(1024 * mib, 16), 64 * mib)
        self.assertEqual(M.pick_chunk(512 * mib, 16), 32 * mib)
        self.assertEqual(M.pick_chunk(4096 * mib, 16), 256 * mib)      # at most 256 MiB
        self.assertEqual(M.pick_chunk(16 * mib, 16), 16 * mib)         # at least 16 MiB
        self.assertEqual(M.pick_chunk(1024 * mib, 1), 64 * mib)        # one connection: as before


class LiveProgress(unittest.TestCase):
    def setUp(self):
        self.progress = M.Progress(1 << 30, out=io.StringIO(), clock=Clock())
        for p in (mock.patch.object(M, "_PROGRESS", [self.progress]),
                  mock.patch.object(M.time, "sleep", lambda s: None),
                  mock.patch.object(M, "_ANY_BYTES", [True]), mock.patch.dict(M._cdn, {}, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_the_bytes_of_a_range_are_counted_as_they_arrive(self):
        body = bytes(1 << 20)
        seen = []

        class Slow(base.Response):
            def read(self, n=-1):
                seen.append(test.progress.done)             # what the line showed before this block came
                return super().read(n)

        test = self

        def opener(req, timeout=None):
            return Slow(body, 206, {"Content-Range": "bytes 0-%d/%d" % (len(body) - 1, len(body))})

        with mock.patch.object(M.urllib.request, "urlopen", opener):
            self.assertEqual(M.get("https://example.invalid/f", 0, len(body) - 1), body)
        self.assertEqual(self.progress.done, len(body))
        self.assertGreater(len(set(seen)), 2, seen)             # it moved during the range, not once at its end

    def test_a_try_that_fails_takes_its_bytes_back(self):
        body = bytes(1 << 20)
        calls = []

        def opener(req, timeout=None):
            calls.append(1)
            if len(calls) == 1:                                  # the first try breaks half way: a short range
                return base.Response(body[:len(body) // 2], 206,
                                     {"Content-Range": "bytes 0-%d/%d" % (len(body) - 1, len(body))})
            return base.Response(body, 206, {"Content-Range": "bytes 0-%d/%d" % (len(body) - 1, len(body))})

        with mock.patch.object(M.urllib.request, "urlopen", opener), \
                mock.patch.object(M.sys, "stderr", io.StringIO()):
            self.assertEqual(M.get("https://example.invalid/f", 0, len(body) - 1), body)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.progress.done, len(body))          # once, not one and a half times

    def test_the_line_never_says_100_before_the_last_byte(self):
        out = io.StringIO()
        p = M.Progress(5_040_000_000, 5_039_000_000, out=out)
        p.show(force=True)
        self.assertIn("5.03 / 5.04 GB (99%)", out.getvalue())
        p.add(1_000_000)
        p.show(force=True)
        self.assertIn("5.04 / 5.04 GB (100%)", out.getvalue().splitlines()[-1])


class Stall(unittest.TestCase):
    def test_no_byte_for_half_a_minute_says_so_once_a_minute(self):
        c = Clock()
        p = M.Progress(1 << 30, out=io.StringIO(), clock=c)
        out = io.StringIO()
        note = M.StallNote(p, "huggingface.co", out=out)
        p.add(1000)
        c.t += 10
        self.assertIsNone(note.check())
        c.t += 25
        self.assertIn("no data for 35 s from huggingface.co", note.check())
        c.t += 30
        self.assertIsNone(note.check())                          # said less than a minute ago
        c.t += 31
        self.assertIn("no data for 96 s", note.check())
        p.add(1000)                                              # bytes again: nothing to say
        self.assertIsNone(note.check())
        self.assertEqual(out.getvalue().count("[!]"), 2)


class ReadAhead(base.FetchCase):
    def test_a_fetch_ends_at_the_whole_size_and_counts_nothing_twice(self):
        err = self.fetch(base.Mirror())
        lines = [x for x in err.splitlines() if "MTP draft layer:" in x]
        self.assertIn("(100%)", lines[-1])
        self.assertEqual(M._PROGRESS[0].done, len(base.A) + len(base.B))
        self.assertIn("The draft layer's tensors: 2", err)

    def test_wrong_bytes_fetched_again_are_counted_once(self):
        self.fetch(base.Mirror(wrong=()))
        (self.out / "tensors" / "mtp.a.bin").write_bytes(bytes(len(base.A)))    # same size, wrong bytes
        (self.out / "mtp-inventory.json").unlink()                              # read again: the tensor is checked
        self.fetch(base.Mirror())
        self.assertEqual(self.tensor("mtp.a"), base.A)
        self.assertEqual(M._PROGRESS[0].done, len(base.A) + len(base.B))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/test_long_prompt_bookkeeping.py - the server's own work on a long prompt's ids (serve/conversation_cache.py):
the id line, the turn boundaries, the common prefix and the pruned checkpoints, each against its plain definition."""
from __future__ import annotations

import random
import unittest

from serve import conversation_cache as cc


def plain_prune(points, cap, pinned=None):
    """spread_prune's rule, one victim at a time over every point."""
    pts = sorted({p for p in points if p > 0})
    if cap <= 0:
        return pts
    pin = pinned or set()
    while len(pts) > cap:
        if len(pts) < 3 or cap < 2:
            pts.pop(0)
            continue
        gaps = [((pts[i + 1] - pts[i - 1]) / (pts[-1] - pts[i - 1]), i) for i in range(1, len(pts) - 1)
                if pts[i] not in pin]
        pts.pop(min(gaps)[1] if gaps else 1)
    return pts


class IdTextTest(unittest.TestCase):
    def test_a_conversation_that_grows_and_is_edited(self):
        rng = random.Random(1)
        text = cc.IdText()
        ids: list = []
        for turn in range(12):
            ids = ids + [rng.randrange(250000) for _ in range(rng.choice([0, 1, 700, 4096, 9000]))]
            if turn == 6:
                ids[5000:5003] = [1, 2]            # an edit shifts every later block
            if turn == 9:
                ids = ids[:4096]                   # a shorter prompt, a whole block long
            self.assertEqual(text.join(ids), ",".join(str(int(t)) for t in ids))
            self.assertEqual(text.join(tuple(ids)), ",".join(str(int(t)) for t in ids))

    def test_a_bad_id_raises_and_leaves_the_text_usable(self):
        text = cc.IdText()
        text.join([1, 2, 3])
        with self.assertRaises(ValueError):
            text.join([1, "x", 3])
        self.assertEqual(text.join([1, 2, 3, 4]), "1,2,3,4")

    def test_nothing(self):
        self.assertEqual(cc.IdText().join([]), "")


class BoundariesTest(unittest.TestCase):
    def test_turn_boundaries(self):
        rng = random.Random(2)
        for n in (0, 1, 2, 50, 3000):
            ids = [rng.randrange(6) for _ in range(n)]
            for limit in (None, 0, 1, 2, n // 2, n, n + 5):
                hi = n if limit is None else min(n, limit)
                self.assertEqual(cc.turn_boundaries(ids, 3, limit), [i for i in range(1, hi) if ids[i] == 3])
        self.assertEqual(cc.turn_boundaries([3, 3, 3], -1), [])

    def test_longest_common_prefix(self):
        a = list(range(1000))
        for at in (0, 1, 499, 500, 998, 999):
            b = list(a)
            b[at] = -1
            self.assertEqual(cc.longest_common_prefix(a, b), at)
            self.assertEqual(cc.longest_common_prefix(a, b, limit=400), min(at, 400))
        self.assertEqual(cc.longest_common_prefix(a, a[:10]), 10)
        self.assertEqual(cc.longest_common_prefix([], a), 0)

    def test_spread_prune(self):
        rng = random.Random(3)
        for _ in range(300):
            pts = [rng.randrange(1, 4000) for _ in range(rng.randrange(0, 60))]
            pins = {p for p in pts if rng.random() < rng.choice([0.0, 0.1, 1.0])}
            for cap in (0, 1, 2, 3, 8, 32):
                self.assertEqual(cc.spread_prune(pts, cap, pins), plain_prune(pts, cap, pins), (pts, cap, pins))


if __name__ == "__main__":
    unittest.main()

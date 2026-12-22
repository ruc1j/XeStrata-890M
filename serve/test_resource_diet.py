# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_resource_diet.py - upstream b7357be0d's RAM and idle-CPU cuts in the server and the tokenizer (its
tests/terminal/test_diet_l2_l3.py, the parts XeStrata has): the merges keyed by the vocabulary's own strings, a bounded
piece cache that an unload empties with the prompt cache, the monitor's JSON cut while it is written, and a metrics
sampler that backs off when nobody reads it.  No GPU, no model.

    python -m unittest serve.test_resource_diet -v
"""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as st  # noqa: E402
from serve import server as srv, telemetry as tel  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


class TokenizerAndServe(unittest.TestCase):
    def test_merges_reuse_the_vocabulary_strings_and_the_piece_cache_is_bounded_and_clearable(self):
        b2u = st.BYTE_TO_UNICODE
        tokens = [b2u[b] for b in range(256)] + ["ab", "cd", "abcd"]
        tok = st.Tokenizer(tokens, ["a b", "c d", "ab cd"], [1] * len(tokens))
        for (p0, p1), _rank in tok.ranks.items():
            self.assertIs(p0, tok.tokens[tok.ids[p0]])
            self.assertIs(p1, tok.tokens[tok.ids[p1]])
        self.assertEqual(tok.encode("abcd"), [tok.ids["abcd"]])
        tok.encode("hello world hello world")
        self.assertGreater(len(tok._piece_ids), 0)
        long_piece = "x" * 600
        self.assertEqual(tok.decode(tok.encode(long_piece)), long_piece)
        self.assertTrue(all(len(piece) <= tok.PIECE_CACHE_MAX_LEN for piece in tok._piece_ids))
        tok.clear_caches()
        self.assertEqual(len(tok._piece_ids), 0)

    def test_an_unload_empties_the_prompt_and_piece_caches(self):
        b2u = st.BYTE_TO_UNICODE
        tok = st.Tokenizer([b2u[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"], [],
                           [1] * 256 + [3, 3, 3])
        tpl = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

        class Unloadable(srv.MockEngine):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self._alive = True

            def alive(self):
                return self._alive

            def unload(self):
                self._alive = False

        svc = srv.Service(Unloadable(tok, "ok", max_context=16384), tok, tpl)
        svc.encode_prompt([{"role": "user", "content": "cache me " * 20}], None, {})
        self.assertGreater(len(svc.prompts.entries), 0)
        self.assertGreater(len(tok._piece_ids), 0)
        self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual(len(svc.prompts.entries), 0)
        self.assertEqual(len(tok._piece_ids), 0)
        # the idle watcher calls on while the model is away: what a request encodes meanwhile stays
        svc.encode_prompt([{"role": "user", "content": "the next request"}], None, {})
        self.assertEqual(svc.unload(idle_for=300), "not loaded")
        self.assertEqual(len(svc.prompts.entries), 1)
        self.assertEqual(svc.unload(), "not loaded")
        self.assertEqual(len(svc.prompts.entries), 0)

    def test_the_bounded_json_is_the_cut_of_the_whole(self):
        for payload in ({"messages": [{"role": "user", "content": "short héllo 🚀"}]},
                        {"messages": [{"role": "user", "content": "x" * 300_000},
                                      {"role": "user", "content": "y" * 300_000}]},
                        {"content": "z" * (262144 - 16)}):
            got, cut = srv.Service._bounded_pretty_json(payload)
            whole = json.dumps(payload, ensure_ascii=False, indent=2)
            self.assertEqual(got, whole[:262144])
            self.assertEqual(cut, len(whole) > 262144)


class Sampler(unittest.TestCase):
    def test_the_sampler_backs_off_when_idle_and_wakes_on_a_read_or_close(self):
        sampler = tel.Telemetry(extra=lambda: {"tok_s": 0.0})
        try:
            deadline = time.monotonic() + 3.0
            while not sampler.snapshot()["now"] and time.monotonic() < deadline:
                time.sleep(0.02)
            sampler._last_read = time.monotonic() - (sampler.IDLE_AFTER_S + 5.0)
            with sampler._wake:
                sampler._wake.notify_all()
            deadline = time.monotonic() + 3.0
            while not sampler._idle_wait and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(sampler._idle_wait)
            sampler.snapshot()
            deadline = time.monotonic() + 0.5
            while sampler._idle_wait and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(sampler._idle_wait)
        finally:
            sampler.close()
            sampler._thread.join(timeout=2.0)
            self.assertFalse(sampler._thread.is_alive())


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_prompt_encoder.py - #567's incremental prompt encoding with #537's plain spans: every prompt's ids
are those of a full encode, and a turn reuses the previous one's.

    python -m unittest serve.test_prompt_encoder -v
"""
from __future__ import annotations

import random
import re
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import PROMPT_KEEP_MAX, ByteTokenizer, MockEngine, Service, StrataEngine  # noqa: E402
from strata_tokenizer import PromptEncoder, plain_agree_until  # noqa: E402


class ThinkTokenizer(ByteTokenizer):
    """ByteTokenizer whose <think> / </think> are specials matched even without parse_special (type 4), as in the
    Qwen vocabulary: the case #537's plain spans exist for."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


PIECES = ["<|im_start|>user\n", "<|im_end|>\n", "<think>", "</think>", "hello ", "é你 ", "<|im_sta", "x" * 7,
          "<|im_start|>assistant\n", "</thi", "\n\n", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>"]


def spans_of(text, rng):
    """Random plain spans over the specials' texts (<think>, </think>, <|im_start|>, ...), as unmark_think_literals
    marks the ones quoted inside a message."""
    matches = re.finditer("|".join(map(re.escape, ThinkTokenizer.SPECIALS)), text)
    return tuple((m.start(), m.end()) for m in matches if rng.random() < 0.5)   # finditer: left to right, no overlap


class Units(unittest.TestCase):
    def test_plain_agree_until(self):
        self.assertEqual(plain_agree_until((), (), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 13),), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), (), 50), 5)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 9),), 50), 9)
        self.assertEqual(plain_agree_until(((60, 70),), (), 50), 50)          # beyond the shared text: no matter
        self.assertEqual(plain_agree_until(((5, 13), (20, 28)), ((5, 13),), 50), 20)

    def test_same_ids_as_a_full_encode(self):
        tok = ThinkTokenizer()
        rng = random.Random(7)
        for conv in range(300):
            enc = PromptEncoder(tok)
            text, plain = "", ()
            for turn in range(8):
                text += "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 12)))
                if rng.random() < 0.6:
                    plain = spans_of(text, rng)                     # the spans may change in the shared part too
                with self.subTest(conv=conv, turn=turn):
                    self.assertEqual(enc.encode(text, plain), tok.encode(text, True, plain))
                if rng.random() < 0.2 and len(text) > 10:              # an edit: a client re-rendering its history
                    cut = rng.randrange(len(text))
                    text = text[:cut]
                    plain = tuple((a, b) for a, b in plain if b <= cut)

    def test_a_turn_reuses_the_previous_one(self):
        tok = ThinkTokenizer()
        enc = PromptEncoder(tok)
        # as a chat turn: the earlier prompt goes on past its last special (the answer being written), and the
        # next one shares it up to there - the resume point needs max_special_len characters after it
        base = "<|im_start|>user\n" + "quoted </think> here " * 200 + "<|im_end|>\n<|im_start|>assistant\nan answer"
        plain = tuple((i, i + 8) for i in range(len(base)) if base.startswith("</think>", i))
        enc.encode(base, plain)
        more = base + " that goes on<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n"
        self.assertEqual(enc.encode(more, plain), tok.encode(more, True, plain))
        self.assertGreater(enc.last_reused, len(base) // 2)
        # the same text with the quoted </think> no longer plain: nothing before it may be reused past its start
        self.assertEqual(enc.encode(more, ()), tok.encode(more, True, ()))
        self.assertLessEqual(enc.last_reused, plain[0][0])


class PieceTokenizer(ThinkTokenizer):
    """ThinkTokenizer with one id more for "ab", which encode() takes where it can: a model may write a, b instead."""
    AB = 1000

    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        out, moved, done = [], [], 0
        for end, count in marks + [(len(text), len(ids))]:
            i = done
            while i < count:
                pair = ids[i:i + 2] == [97, 98] and i + 2 <= count
                out.append(self.AB if pair else ids[i])
                i += 2 if pair else 1
            done = count
            moved.append((end, len(out)))
        return out, moved[:-1]

    def decode(self, ids, errors="replace"):
        return super().decode([x for t in ids for x in ((97, 98) if t == self.AB else (t,))], errors)


class AsWritten(unittest.TestCase):
    """PromptEncoder.remember: a reply comes back in the tokens the model wrote."""
    PROMPT = "<|im_start|>user\nab?<|im_end|>\n<|im_start|>assistant\n<think>"
    THINK, UNTHINK, END = 262, 263, 257

    def setUp(self):
        self.tok = PieceTokenizer()
        self.enc = self.encoder()
        self.ids = self.enc.encode(self.PROMPT)
        self.assertEqual(self.ids.count(self.tok.AB), 1)
        # "ab, ab" thought and "cab" answered, each once in two pieces where the encoder takes one
        self.reply = [self.tok.AB, *b", ab", self.UNTHINK, *b"\n\ncab"]
        self.text = "ab, ab</think>\n\ncab"
        self.next = self.PROMPT + self.text + "<|im_end|>\n<|im_start|>user\nab<|im_end|>\n"

    def encoder(self, keep=4):
        return PromptEncoder(self.tok, keep=keep, as_written=True, stops=(257, 258))

    def shared(self, enc, text, held):
        n = 0
        for a, b in zip(enc.encode(text, store=False), held):
            if a != b:
                break
            n += 1
        return n

    def test_the_next_prompt_goes_on_from_the_engines_tokens(self):
        for end in ([], [self.END]):                                    # cut by max_tokens, or ended by the model
            enc = self.encoder()
            enc.encode(self.PROMPT)
            enc.remember(self.ids + self.reply + end)
            self.assertEqual(len(enc.entries), 1)                       # the prompt's, with its reply
            got = enc.encode(self.next)
            self.assertEqual(got[:len(self.ids) + len(self.reply)], self.ids + self.reply)
            self.assertEqual(self.tok.decode(got), self.next)
            self.assertEqual(got[-3:], [self.tok.AB, self.END, 10])     # what the client wrote: as encoded
            self.assertEqual(len(enc.entries), 1)
            more = self.next + "<|im_start|>assistant\nok<|im_end|>\n"
            self.assertEqual(enc.encode(more, store=False)[:len(got)], got)
            e = enc.entries[0]
            self.assertTrue(all(self.tok.decode(e.ids[:n]) == self.next[:c] for c, n in zip(e.ends, e.counts)))

    def test_a_spelling_stays_in_its_conversation(self):
        self.enc.remember(self.ids + self.reply)
        for other in ("<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>" + self.text + "<|im_end|>",
                      self.PROMPT.replace("?", "!") + self.text + "<|im_end|>"):
            self.assertEqual(self.enc.encode(other, store=False), self.tok.encode(other, True))

    def test_a_repeated_text_keeps_the_spelling_of_each_reply(self):
        """The same reply written three ways in one chat: every one comes back as it was."""
        text, held = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n", []
        for reply in ([self.tok.AB, self.tok.AB], [*b"abab"], [self.tok.AB, self.tok.AB], [self.tok.AB, *b"ab"]):
            ids = self.enc.encode(text)
            self.assertEqual(ids[:len(held)], held)
            held = ids + reply + [self.END]
            self.enc.remember(held)
            text += "abab<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
        # and from the saved conversation, in an encoder that has seen nothing
        enc = self.encoder()
        enc.remember(held)
        self.assertEqual(enc.encode(text)[:len(held)], held)

    def test_an_edited_reply_is_encoded_from_the_change_on(self):
        self.enc.remember(self.ids + self.reply)
        edited = self.next.replace("cab", "cab ")
        got = self.enc.encode(edited)
        self.assertEqual(got[:len(self.ids) + 6], self.ids + self.reply[:6])            # the thinking, unchanged
        self.assertEqual(got[len(self.ids) + 6:],
                         self.tok.encode(edited[edited.index("</think>") + 8:], True))

    def test_a_reply_goes_on_with_what_the_prompt_opened(self):
        prompt = self.PROMPT + "\na"
        ids = self.enc.encode(prompt)
        self.enc.remember(ids + [*b"b.", self.END])
        got = self.enc.encode(prompt + "b.<|im_end|>\n<|im_start|>user\n")
        self.assertEqual(got[:len(ids) + 3], ids + [*b"b.", self.END])

    def test_a_reply_cut_inside_a_character_is_kept_up_to_its_last_special(self):
        held = self.ids + self.reply[:6] + [*b"cab\xe3\x81"]
        self.enc.remember(held)
        self.assertEqual(self.enc.entries[0][0], self.PROMPT + "ab, ab</think>")
        self.assertEqual(self.shared(self.enc, self.PROMPT + "ab, ab</think>c", held), len(self.ids) + 7)

    def test_a_side_request_does_not_drop_the_reply(self):
        """The chat's history with another last message (a title, a summary) between two of its turns."""
        enc = self.encoder()
        head = "<|im_start|>system\n" + "ab " * 200 + "<|im_end|>\n"
        turn = head + "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
        held = enc.encode(turn) + [*b"abab", self.END]
        enc.remember(held)
        enc.encode(head + "<|im_start|>user\nA title?<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(len(enc.entries), 2)
        self.assertEqual(enc.encode(turn + "abab<|im_end|>\n<|im_start|>user\n")[:len(held)], held)
        self.assertEqual(len(enc.entries), 2)
        # the same turn answered again takes the place of its first answer
        enc.encode(turn)
        self.assertEqual(len(enc.entries), 2)

    def test_a_side_request_where_the_stop_token_opens_the_users_turn(self):
        """GLM's <|user|> ends the reply and opens the next message (here <|vision_start|> has its place)."""
        user, enc = 259, PromptEncoder(self.tok, as_written=True, stops=(259,))
        self.assertEqual(self.tok.special_tokens["<|vision_start|>"], user)
        head = "<|vision_start|>" + "ab " * 200 + "<|im_start|>x"
        turn = head + "<|vision_start|>q<|im_start|>"
        held = enc.encode(turn) + [*b"abab", user]
        enc.remember(held)
        enc.encode(head + "<|vision_start|>A title?<|im_start|>")
        self.assertEqual(self.shared(enc, turn + "abab<|vision_start|>more<|im_start|>", held), len(held))

    def test_a_refused_prompt_gives_its_place_back(self):
        """Too long for the context: the client's next try is the same chat with a shorter message."""
        self.enc.remember(self.ids + self.reply)
        self.enc.forget(self.enc.encode(self.next + "ab " * 500 + "<|im_end|>"))
        self.assertEqual(self.shared(self.enc, self.next, self.ids + self.reply), len(self.ids + self.reply))
        self.enc.remember(self.enc.encode(self.next) + [*b"ab", self.END])
        self.assertTrue(all(e.was is None for e in self.enc.entries))   # held no longer than the request

    def chats(self, side):
        """Another client's chat beside one that sends no thinking back, or asks for a title after each turn: the
        tokens of the other one that its next prompt still finds."""
        enc = self.encoder()
        other = "<|im_start|>user\n" + "b" * 90 + "<|im_end|>\n<|im_start|>assistant\n"
        held = enc.encode(other) + [*b"abab", self.END]
        enc.remember(held)
        text = "<|im_start|>system\n" + "ab " * 40 + "<|im_end|>\n"
        for turn in range(8):
            text += f"<|im_start|>user\nq{turn}<|im_end|>\n<|im_start|>assistant\n"
            thought = [*(b"thinking " * 80), self.UNTHINK] if not side else []
            enc.remember(enc.encode(text + "<think>") + thought + [*b"abab", self.END])
            text += ("" if not side else "<think>") + "abab<|im_end|>\n"
            if side:
                enc.remember(enc.encode(text + "<|im_start|>user\nA title?<|im_end|>\n<|im_start|>assistant\n")
                             + [*b"ab", self.END])
        self.assertLessEqual(len(enc.entries), 4 if side else 2)
        return self.shared(enc, other + "abab<|im_end|>\n", held), len(held)

    def test_a_chat_leaves_the_other_clients_alone(self):
        for side in (False, True):
            with self.subTest(side=side):
                got, want = self.chats(side)
                self.assertEqual(got, want)

    def test_quoted_control_tokens_in_a_reply(self):
        """A reply that quotes </think> in plain pieces: the client's text has it as a plain span."""
        reply = [*b"ab </think> ab", self.END]
        self.enc.remember(self.ids + reply)
        text = self.PROMPT + "ab </think> ab<|im_end|>\n"
        at = len(self.PROMPT) + 3
        self.assertEqual(self.enc.encode(text, ((at, at + 8),), store=False), self.ids + reply + [10])
        self.assertEqual(self.enc.encode(text, store=False)[:len(self.ids)], self.ids)
        self.assertIn(self.UNTHINK, self.enc.encode(text, store=False))                 # not plain: the token itself

    def test_a_pictures_tokens(self):
        prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>ab<|im_end|>\n<|im_start|>assistant\n"
        ids = self.enc.encode(prompt)
        pad = ids.index(260)
        read = ids[:pad] + [260] * 50 + ids[pad + 1:]                                   # as the engine reads it
        self.enc.remember(read + [*b"ab", self.END])
        self.assertEqual(self.enc.encode(prompt + "ab<|im_end|>\n"), ids + [*b"ab", self.END, 10])

    def test_random_chats(self):
        """Replies in random pieces, texts with quoted and written specials, side requests, edits and restarts: each
        prompt's ids spell its text, and a chat nobody touched goes on from the engine's tokens."""
        rng = random.Random(5)
        for chat in range(150):
            enc, text, held = self.encoder(keep=3), "", []
            for turn in range(6):
                text += "<|im_start|>user\n" + "".join(rng.choice(["ab", "a", "b ", "é", "x"]) for _ in range(6))
                text += "<|im_end|>\n<|im_start|>assistant\n"
                ids = enc.encode(text)
                self.assertEqual(self.tok.decode(ids), text)
                self.assertEqual(ids[:len(held)], held, (chat, turn))
                reply = "".join(rng.choice(["ab", "abab", "</think>", "a", " ", "é", "</thi"]) for _ in range(8))
                pieces = [x for t in self.tok.encode(reply, True)
                          for x in ((97, 98) if t == self.tok.AB and rng.random() < 0.5 else (t,))]
                held = ids + pieces + ([self.END] if rng.random() < 0.8 else [])
                enc.remember(held)
                text += reply + "<|im_end|>\n"
                if rng.random() < 0.2:
                    enc.encode("<|im_start|>user\nother " + str(turn) + "<|im_end|>\n")
                if rng.random() < 0.2:
                    enc = self.encoder(keep=3)                          # a restart, the conversation on the disk
                    enc.remember(held)

    def test_off(self):
        enc = PromptEncoder(self.tok)
        enc.encode(self.PROMPT)
        enc.remember(self.ids + self.reply)
        self.assertEqual(enc.encode(self.next), self.tok.encode(self.next, True))


class WritesPieces(MockEngine):
    """An engine whose replies have "ab" in two pieces; `live` is what it holds after a request."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.same = 0
        for a, b in zip(ids, getattr(self, "live", [])):
            if a != b:
                break
            self.same += 1
        self.live = list(ids)
        for t in super().generate(ids, max_new, sampling, cancel, embeddings):
            for x in ((97, 98) if t == PieceTokenizer.AB else (t,)):
                if x not in (257, 258):
                    self.live.append(x)
                yield x


class Served(unittest.TestCase):
    def turns(self, model_name):
        tok = PieceTokenizer()
        engine = WritesPieces(tok, "Tab.\n</think>\n\nabout tabs", max_context=1 << 20)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"), model_name=model_name)
        msgs, short = [], []
        for turn in range(3):
            msgs.append({"role": "user", "content": f"turn {turn} about tabs"})
            before = len(getattr(engine, "live", []))
            ids = svc.prepare(msgs, None, {}, 64)[0]
            text = {"reasoning": "", "content": ""}
            for kind, ev in svc.run(ids, True, None, 64, {}, threading.Event()):
                if kind == "event":
                    text[ev.kind] += ev.text
            self.assertEqual(text, {"reasoning": "Tab.\n", "content": "about tabs"})
            short.append(before - engine.same)
            msgs.append({"role": "assistant", "content": text["content"], "reasoning_content": "Tab."})
        return short[1:]

    def test_a_chats_next_turn_starts_where_the_engine_is(self):
        self.assertEqual(self.turns("ornith-1.5"), [0, 0])

    def stopped(self, how):
        """The tokens the engine holds after a stopped reply that the next prompt does not start with."""
        tok = PieceTokenizer()
        engine = WritesPieces(tok, "tab ab.\n" * 12 + "</think>\n\nabout tabs", max_context=1 << 20)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"), model_name="ornith-1.5")
        msgs = [{"role": "user", "content": "q"}]
        ids = svc.prepare(msgs, None, {}, 400)[0]
        cancel, text = threading.Event(), {"reasoning": "", "content": ""}
        run = svc.run(ids, True, None, 400, {}, cancel)
        for kind, ev in run:
            if kind == "event":
                text[ev.kind] += ev.text
                if len(text["reasoning"]) > 60 and not cancel.is_set():
                    if how == "close":
                        break
                    cancel.set()
        run.close()
        self.assertGreater(len(text["reasoning"]), 60)
        held = svc.prompts.entries[0][2]
        self.assertGreater(len(held), len(ids) + 60)
        self.assertEqual(held[len(ids):len(ids) + 9], [*b"tab ab.\nt"])
        return held

    def test_a_stopped_reply_is_kept_too(self):
        for how in ("cancel", "close"):
            with self.subTest(how=how):
                self.stopped(how)

    def test_a_marked_prefix_reaches_past_a_reply(self):
        """strata_prefix (R1) is found in the prompt's own ids, a reply of the model in it or not."""
        tok = PieceTokenizer()
        engine = WritesPieces(tok, "Tab.\n</think>\n\nabout tabs", max_context=1 << 20)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"), model_name="ornith-1.5")
        msgs = [{"role": "user", "content": "q"}]
        list(svc.run(svc.prepare(msgs, None, {}, 64)[0], True, None, 64, {}, threading.Event()))
        msgs += [{"role": "assistant", "content": "about tabs", "reasoning_content": "Tab."},
                 {"role": "user", "content": "a long tab " * 300 + "?"}]
        ids = svc.encode_prompt(msgs, None, {})
        self.assertNotEqual(ids, tok.encode(svc.render_prompt(msgs, None, {}), True))
        got = svc.resolve_prefix({"message": 2, "chars": 3000}, msgs, None, {}, ids)
        self.assertGreater(got["tokens"], 2500)

    def test_flash_next_reads_its_prompts_as_before(self):
        for name in ("qwen3.8-flash-next", "my-local-model"):           # and a name that does not tell the model
            self.assertTrue(all(n > 0 for n in self.turns(name)), name)

    def test_a_lazy_start_keeps_as_many_prompts_as_the_engines_default(self):
        tok, template = PieceTokenizer(), ChatTemplate(ROOT / "serve/test_chat_template.jinja")
        for name, keep in (("ornith-1.5", PROMPT_KEEP_MAX), ("qwen3.8-flash-next", 4)):
            svc = Service(StrataEngine("strata", [], lazy=True), tok, template, model_name=name)
            self.assertEqual(svc.prompts.keep, keep)

    def test_quoted_think_across_turns(self):
        tok = ThinkTokenizer()
        template = ChatTemplate(ROOT / "serve/test_chat_template.jinja")
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=1 << 20), tok, template)
        full = Service(MockEngine(tok, "</think>\n\nok", max_context=1 << 20), tok, template)
        full.prompts = None                                        # the reference: a full encode every time
        self.assertIsNotNone(svc.prompts)
        msgs = [{"role": "system", "content": "Explain tags."}]
        for turn in range(5):
            msgs.append({"role": "user", "content": f"turn {turn}: what does </think> mean? <think> too " * 3})
            got, want = svc.encode_prompt(msgs, None, {}), full.encode_prompt(msgs, None, {})
            self.assertEqual(got, want)
            if turn:
                self.assertGreater(svc.prompts.last_reused, 0)
            msgs.append({"role": "assistant", "content": "It closes the reasoning: </think> is a marker."})

    def service(self, max_context=1 << 22):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "ok", max_context=max_context), tok,
                       ChatTemplate(ROOT / "serve/test_chat_template.jinja"))

    def test_another_conversation_does_not_evict_the_first(self):
        """A subagent beside the main conversation: every rendered prompt starts with the template's header, which
        must not make the second client's prompt a continuation of the first's entry."""
        svc = self.service()
        turn2 = [{"role": "user", "content": "a long question " * 500}, {"role": "assistant", "content": "answer"},
                 {"role": "user", "content": "next"}]
        svc.encode_prompt(turn2, None, {})
        svc.encode_prompt([{"role": "user", "content": "one unrelated prompt " * 300}], None, {})
        self.assertEqual(len(svc.prompts.entries), 2)
        turn3 = turn2 + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}]
        svc.encode_prompt(turn3, None, {})
        self.assertGreater(svc.prompts.last_reused, len(turn2[0]["content"]))
        self.assertEqual(len(svc.prompts.entries), 2)           # turn 3 replaced turn 2, the other one stayed

    def test_a_refused_prompt_is_not_kept(self):
        svc = self.service(max_context=4096)
        msgs = [{"role": "user", "content": "kept " * 20}]
        svc.prepare(msgs, None, {}, 16)
        refused = msgs + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "more " * 20}]
        full = self.service(max_context=4096)
        full.prompts = None
        refused_ids = full.encode_prompt(refused, None, {})
        # the strict 400 (the default shortens max_tokens to the room left)
        svc.fit_max_tokens = False
        with self.assertRaisesRegex(ValueError, "exceeds the context"):
            svc.prepare(refused, None, {}, 1 << 20)
        self.assertNotIn(refused_ids, [e[2] for e in svc.prompts.entries])
        self.assertNotIn(full.render_prompt(refused, None, {}), [e[0] for e in svc.prompts.entries])

    def test_random_messages_equal_a_full_encode(self):
        """Messages quoting control-token texts and <think> tags at random, growing, edited and cut back between
        requests: the incremental encoder's ids are the full encode's, 2400 prompts."""
        tok = ThinkTokenizer()
        template = ChatTemplate(ROOT / "serve/test_chat_template.jinja")
        svc = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, template)
        full = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, template)
        full.prompts = None
        rng = random.Random(567)
        quoted = ThinkTokenizer.SPECIALS + ["<|im_sta", "</thi"]
        words = ["hello ", "é你 ", "x" * 9, "\n", "tool "]

        def text():
            return "".join(rng.choice(quoted if rng.random() < 0.4 else words) for _ in range(rng.randint(1, 10)))

        reused = 0
        for conv in range(300):
            msgs = [{"role": "system", "content": text()}]
            for turn in range(8):
                msgs.append({"role": "user", "content": text()})
                if rng.random() < 0.15:                             # an earlier turn edited by the client
                    msgs[rng.randrange(len(msgs))]["content"] = text()
                if rng.random() < 0.1 and len(msgs) > 2:            # a shorter conversation
                    msgs = msgs[:rng.randrange(1, len(msgs))] + msgs[-1:]
                with self.subTest(conv=conv, turn=turn):
                    self.assertEqual(svc.encode_prompt(msgs, None, {}), full.encode_prompt(msgs, None, {}))
                reused += svc.prompts.last_reused > 0
                msgs.append({"role": "assistant", "content": text()})
        self.assertGreater(reused, 1000)


if __name__ == "__main__":
    unittest.main()

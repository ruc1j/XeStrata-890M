# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Qwen4-35B-A3B through serve: Qwen's own chat template (third_party/main/qwen4-35b-a3b/chat_template.jinja) on
serve's own paths (the request readers of frontend, Service.render_prompt, the HTTP APIs with a mock engine), for the
levels off / low / high / xhigh, the words that would make the template raise (medium, max, a conflicting pair), the
thinking levels a client is offered, the model card's sampling and the effort that never moves to the end of the
prompt.  Qwen3.8-Flash-Next's words are checked unchanged.  No engine, no tokenizer file.

    python -m unittest serve.test_qwen4_render
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve import qwen4_dialect as D
from serve.frontend import (ChatTemplate, OutputParser, anthropic_to_messages, budget_effort, effort_kwargs,
                            openai_to_messages)
from serve.server import (EFFORT_TEXT, EOS_IDS, REASONING_CLOSE, REASONING_WRAP_UP, ByteTokenizer, MockEngine, Service,
                          StrataEngine, card_family, effort_end_args, model_card_sampling, serve)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "third_party" / "main" / "qwen4-35b-a3b"
GOLDEN = {name: gold["string"] for name, gold in
          json.loads((DATA / "golden.json").read_text(encoding="utf-8")).items()}
USER = {"role": "user", "content": "What is the weather in Paris?"}
HISTORY = [USER, {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
           {"role": "user", "content": "And Rome?"}]
HEADER = "Reasoning effort is set to {}."
# golden.json's tool list (upstream's tools/qwen4_tok_intake.py) as an OpenAI request sends it
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                         "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": "Web search",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}]


class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class TagTokenizer(ByteTokenizer):
    """The byte tokenizer with `</think>` as a token of its own, as Qwen4's tokenizer has it."""
    TAG, END = "</think>", 248069

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special:
            return super().encode(text)
        out = []
        for k, part in enumerate(text.split(self.TAG)):
            out += ([self.END] if k else []) + super().encode(part, parse_special=True)
        return out

    def decode(self, ids, *args, **kwargs):
        ids, out = list(ids), ""
        while self.END in ids:
            k = ids.index(self.END)
            out, ids = out + super().decode(ids[:k], *args, **kwargs) + self.TAG, ids[k + 1:]
        return out + super().decode(ids, *args, **kwargs)


class Qwen4Service(unittest.TestCase):
    """A Service whose template is Qwen4-35B-A3B's (and one with Qwen3.8-Flash-Next's beside it)."""

    @classmethod
    def setUpClass(cls):
        cls.ct = ChatTemplate(DATA / "chat_template.jinja")
        cls.flash_next = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = Recording(self.tok, "Look it up.</think>Sunny.", max_context=8192)
        self.svc = Service(self.engine, self.tok, self.ct)

    def openai(self, messages=(USER,), **req):
        """The prompt serve renders for a Chat Completions request."""
        req = self.svc.with_shared({"messages": list(messages), **req}, "openai")
        messages, tools, kwargs = openai_to_messages(req)
        return self.svc.render_prompt(messages, tools, kwargs)

    def anthropic(self, **req):
        """The prompt serve renders for a Messages request."""
        req = self.svc.with_shared({"messages": [USER], "max_tokens": 64, **req}, "anthropic")
        messages, tools, kwargs = anthropic_to_messages(req)
        return self.svc.render_prompt(messages, tools, kwargs)


class ServerClosedThinking(Qwen4Service):
    """The thinking the server closes (a spent budget, the loop guard) ends as the template writes it, so the next
    turn's prompt starts with the tokens the engine holds (upstream 0.2.37)."""
    THOUGHT = "17*23 = 391 and 19*21 = 399, so the second one is larger."
    ANSWER = "19*21 is larger."

    def next_turn(self, svc, closing):
        """(what the engine holds after the reply, the next turn's prompt from what the client got back)"""
        held = svc.render_prompt([USER], None, {}) + self.THOUGHT + closing + self.ANSWER + "<|im_end|>"
        reasoning, _, content = (self.THOUGHT + closing + self.ANSWER).partition("</think>")
        history = [USER, {"role": "assistant", "content": content, "reasoning_content": reasoning},
                   {"role": "user", "content": "Thanks."}]
        return held, svc.render_prompt(history, None, {})

    def test_the_next_turn_continues_the_engines_tokens(self):
        for closing in (self.svc._reasoning_wrap_up(None), self.svc._reasoning_close_text(None)):
            held, prompt = self.next_turn(self.svc, closing)
            self.assertTrue(prompt.startswith(held), closing)
        held, prompt = self.next_turn(self.svc, REASONING_WRAP_UP)       # the Qwen form's, what it did before
        self.assertFalse(prompt.startswith(held))

    def test_the_servers_close_after_an_open_quote_ends_the_thinking(self):
        for thought in ('- "', "again, `", 'said "yes" and then "', "a `b` c `"):
            parser = OutputParser(thinking=True)
            events = parser.feed(thought) + parser.feed(self.svc._reasoning_close_text(parser))
            events += parser.feed("The answer is 4.") + parser.finish("stop")
            self.assertEqual("".join(e.text or "" for e in events if e.kind == "content"), "The answer is 4.", thought)
        parser = OutputParser(thinking=True)       # the model's own quote of the tag is still one
        events = parser.feed('it writes "</think>" at the end</think>Done.') + parser.finish("stop")
        self.assertEqual("".join(e.text or "" for e in events if e.kind == "content"), "Done.")

    def test_the_other_templates_keep_theirs(self):
        flash_next = Service(self.engine, self.tok, self.flash_next)
        self.assertEqual(flash_next._reasoning_wrap_up(None), REASONING_WRAP_UP)
        self.assertEqual(flash_next._reasoning_close_text(None), REASONING_CLOSE)

        class Parser:
            wrap_up, wrap_up_short = "own", "short"
        self.assertEqual(self.svc._reasoning_wrap_up(Parser()), "own")
        self.assertEqual(self.svc._reasoning_close_text(Parser()), "short")


class Levels(Qwen4Service):
    def test_a_request_with_no_level_is_the_templates_default_high(self):
        self.assertEqual(self.openai(), GOLDEN["plain"])
        self.assertEqual(self.anthropic(), GOLDEN["plain"])

    def test_each_level_renders_the_reference_string(self):
        self.assertEqual(self.openai(reasoning_effort="xhigh"), GOLDEN["effort_xhigh"])
        self.assertEqual(self.openai(reasoning_effort="low"), GOLDEN["effort_low"])
        self.assertEqual(self.openai(reasoning_effort="high"), GOLDEN["plain"])      # high is high, not xhigh
        self.assertEqual(self.openai(reasoning_effort="off"), GOLDEN["effort_off"])
        self.assertTrue(GOLDEN["effort_off"].endswith("<think></think>"))            # off: the tail closes the thinking
        for level in ("xhigh", "low", "high"):
            self.assertTrue(self.openai(reasoning_effort=level).endswith("<think>"), level)   # on: the tail opens it

    def test_medium_which_the_template_does_not_know_is_high(self):
        self.assertEqual(self.openai(reasoning_effort="medium"), GOLDEN["plain"])    # chat.py's default --think
        self.assertEqual(self.openai(reasoning={"effort": "medium"}), GOLDEN["plain"])
        self.assertEqual(self.openai(chat_template_kwargs={"reasoning_effort": "medium"}), GOLDEN["plain"])
        self.assertEqual(self.anthropic(output_config={"effort": "medium"}), GOLDEN["plain"])

    def test_the_words_clients_use_map_to_the_four_levels(self):
        for word, want in (("none", "off"), ("minimal", "off"), ("disabled", "off"), (False, "off"),
                           ("max", "xhigh"), ("maximum", "xhigh"), ("XHIGH", "xhigh"), (" Low", "low")):
            self.assertIn(HEADER.format(want), self.openai(reasoning_effort=word), word)
        with self.assertRaises(ValueError):
            self.openai(reasoning_effort="turbo")

    def test_the_levels_the_web_page_offers_all_render(self):
        """/health's "thinking": the page sends the default as no level at all, the others by their names."""
        thinking = self.ct.thinking
        self.assertEqual(thinking, {"levels": ["none", "low", "high", "max"], "default": "high"})
        want = {"none": "off", "low": "low", "high": "high", "max": "xhigh"}
        for level in thinking["levels"]:
            req = {} if level == thinking["default"] else {"reasoning_effort": level}
            self.assertIn(HEADER.format(want[level]), self.openai(**req), level)

    def test_an_anthropic_thinking_budget(self):
        for budget, want in ((1024, "low"), (2048, "high"), (4096, "high"), (8191, "high"), (8192, "xhigh"),
                             (32000, "xhigh")):
            prompt = self.anthropic(thinking={"type": "enabled", "budget_tokens": budget})
            self.assertIn(HEADER.format(want), prompt, budget)
        self.assertEqual(self.anthropic(thinking={"type": "disabled"}), GOLDEN["thinking_false"])

    def test_the_configs_level_and_the_shared_chat_settings(self):
        self.svc.config_effort = "medium"                       # the config's "reasoning_effort"
        self.assertEqual(self.openai(), GOLDEN["plain"])
        self.assertEqual(self.anthropic(), GOLDEN["plain"])
        self.assertEqual(self.openai(reasoning_effort="low"), GOLDEN["effort_low"])
        self.svc.shared = {"reasoning_effort": "max"}           # POST /settings wins over the config
        self.assertEqual(self.openai(), GOLDEN["effort_xhigh"])
        self.svc.shared = {"reasoning_effort": "none"}
        self.assertEqual(self.openai(), GOLDEN["effort_off"])
        self.assertEqual(self.anthropic(), GOLDEN["effort_off"])

    def test_a_kwargs_pair_that_would_raise_is_made_safe(self):
        render = self.svc.render_prompt
        self.assertEqual(render([USER], None, {"reasoning_effort": "medium"}), GOLDEN["plain"])
        self.assertIn(HEADER.format("xhigh"), render([USER], None, {"reasoning_effort": "max"}))
        # the pair conflicts: thinking off wins
        self.assertEqual(render([USER], None, {"enable_thinking": False, "reasoning_effort": "high"}),
                         GOLDEN["effort_off"])
        self.assertEqual(render([USER], None, {"reasoning_effort": "off"}), GOLDEN["effort_off"])
        self.assertEqual(render([USER], None, {"enable_thinking": False}), GOLDEN["thinking_false"])
        self.assertEqual(render([USER], None, {"enable_thinking": True}), GOLDEN["thinking_true"])
        self.assertEqual(self.openai(chat_template_kwargs={"reasoning_effort": "high", "enable_thinking": False}),
                         GOLDEN["thinking_false"])

    def test_the_reply_starts_inside_think_only_when_the_prompt_ends_there(self):
        """What the server tells the parser (prepare's second value) against the prompt's tail, for every request
        that names a level its own way."""
        for req in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "xhigh"},
                    {"reasoning_effort": "max"}, {"reasoning_effort": "off"}, {"reasoning_effort": "none"},
                    {"reasoning_effort": False}, {"chat_template_kwargs": {"enable_thinking": False}},
                    {"chat_template_kwargs": {"reasoning_effort": "off"}},
                    {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"}}):
            with self.subTest(req):
                messages, tools, kwargs = openai_to_messages({"messages": [USER], **req})
                ids, thinking, _max_new = self.svc.prepare(messages, tools, kwargs)
                self.assertEqual(thinking, self.tok.decode(ids).endswith("<think>"))
                self.assertEqual(not thinking, self.tok.decode(ids).endswith("<think></think>"))

    def test_history_and_tools_render_through_serve_too(self):
        self.assertEqual(self.openai(HISTORY), GOLDEN["history_reasoning"])
        self.assertEqual(self.openai(HISTORY, chat_template_kwargs={"preserve_thinking": False}),
                         GOLDEN["history_reasoning_nopreserve"])
        self.assertEqual(self.openai(tools=TOOLS), GOLDEN["tools"])
        # a tool round as a client sends it: the arguments a JSON string, the results in the order they came back
        calls = [{"id": "c1", "type": "function",
                  "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}},
                 {"id": "c2", "type": "function",
                  "function": {"name": "search", "arguments": json.dumps({"q": "paris 75001", "opts": {"a": [1, 2]}})}}]
        round_ = [USER, {"role": "assistant", "content": "", "reasoning_content": "I should call the tool.",
                         "tool_calls": calls},
                  {"role": "tool", "tool_call_id": "c2", "content": "results"},
                  {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"}]
        self.assertEqual(self.openai(round_, tools=TOOLS), GOLDEN["tool_round"])


class EffortStaysAtTheTop(Qwen4Service):
    """The opt-in "effort_position": "end" (#458): Qwen4's template writes the level as its first system turn and the
    prompt must be exactly the template's, so serve never moves it (upstream 2a1cf5423)."""

    class Tok:
        def encode(self, text, parse_special=False):
            return [8678] if text == "system" else [1, 2]

    def test_a_qwen4_config_never_gets_the_tail_role_token(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "engine"
            exe.write_bytes(b"...  --tail-role-token ID --serve: ...")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertIsNone(effort_end_args({"effort_position": "end", "tokenizer": str(DATA)}, str(exe),
                                                  self.Tok()))
                self.assertEqual(out.getvalue(), "")            # nothing is said about a level at the end
                # another model's config keeps its own behaviour: Qwen3.8-Flash-Next's template, and no folder named
                for cfg in ({"effort_position": "end", "tokenizer": str(ROOT / "serve")}, {"effort_position": "end"}):
                    self.assertEqual(effort_end_args(cfg, str(exe), self.Tok()), ["--tail-role-token", "8678"])
            with self.assertRaises(ValueError):                 # an unknown value still raises
                effort_end_args({"effort_position": "sideways", "tokenizer": str(DATA)}, str(exe), self.Tok())

    def test_the_prompt_is_the_templates_whatever_the_service_was_told(self):
        self.svc.effort_end = True                              # (as if the engine had been started for it)
        self.assertEqual(self.openai(reasoning_effort="low"), GOLDEN["effort_low"])
        self.assertEqual(self.openai(reasoning_effort="medium"), GOLDEN["plain"])
        self.assertEqual(self.openai(reasoning_effort="none"), GOLDEN["effort_off"])
        self.assertEqual(self.openai(HISTORY, reasoning_effort="low").count("<|im_start|>system"), 1)
        ids = self.svc.encode_prompt([USER, HISTORY[1], HISTORY[2]], None, {"reasoning_effort": "low"}, store=False)
        marked = self.svc.resolve_prefix({"messages": 2}, [USER, HISTORY[1], HISTORY[2]], None,
                                         {"reasoning_effort": "low"}, ids)
        # the shared prefix is rendered at the request's level too: it reaches past the level, into the conversation
        self.assertIn(USER["content"], self.tok.decode(ids[:marked["tokens"]]))

    def test_flash_next_still_moves_it(self):
        svc = Service(self.engine, self.tok, self.flash_next)
        svc.effort_end = True
        prompt = svc.render_prompt([USER], None, {"reasoning_effort": "low"})
        self.assertTrue(prompt.endswith("<|im_start|>system\n" + EFFORT_TEXT["low"] + "<|im_end|>\n"
                                        "<|im_start|>assistant\n<think>\n"))


class Sampling(Qwen4Service):
    def test_the_template_names_the_card(self):
        """The model's name in a config is the user's own: the template says the model is Qwen4-35B-A3B."""
        for cfg in ({"model_name": "qwen4-35b-a3b-iq4_xs"}, {"model_name": "anything"}, {}):
            self.assertEqual(card_family(cfg, self.ct), "qwen4exp_q4_lite")
        self.assertEqual(card_family({}, self.flash_next), "qwen4exp")
        self.assertEqual(card_family({"model_name": "ornith-1.5"}, self.flash_next), "ornith")
        self.assertIsNone(card_family({"model_name": "qwen4-35b-a3b-iq4_xs"}))           # no template, no card
        self.assertIsNone(card_family({"model_name": "llm-jp-4.1"}, None))

    def test_the_model_card_sampling_follows_the_thinking_state(self):
        thinking = model_card_sampling("qwen4exp_q4_lite", True)
        instruct = model_card_sampling("qwen4exp_q4_lite", False)
        self.assertEqual(thinking, {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(instruct, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        # a greedy request keeps no penalty
        self.assertEqual(model_card_sampling("qwen4exp_q4_lite", False, greedy=True),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
        # the thinking set is the model's own generation_config.json, and its stop ids are the server's
        own = json.loads((DATA / "generation_config.json").read_text(encoding="utf-8"))
        self.assertTrue(own["do_sample"])
        self.assertEqual({k: own[k] for k in ("temperature", "top_p", "top_k")}, thinking)
        self.assertEqual(set(own["eos_token_id"]), set(EOS_IDS))


class Http(Qwen4Service):
    """The APIs end to end with a mock engine: the requests that were a 400 ("Unexpected reasoning effort medium")."""

    def setUp(self):
        super().setUp()
        self.svc.model_arch = card_family({"model_name": "qwen4-35b-a3b-iq4_xs"}, self.ct)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, **body):
        self.engine.sampling = {}
        data = json.dumps({"model": "m", "max_tokens": 64, **body}).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def test_chat_completions_at_medium(self):
        out = self.post("/v1/chat/completions", messages=[USER], reasoning_effort="medium")
        self.assertEqual(self.prompt(), GOLDEN["plain"])
        message = out["choices"][0]["message"]
        self.assertEqual((message.get("reasoning_content"), message["content"]), ("Look it up.", "Sunny."))
        keys = StrataEngine.sampling_keys(self.engine.sampling)
        for want in ("temperature=1.0", "top_p=0.95", "top_k=20"):                  # the card's thinking set
            self.assertIn(want, keys)
        self.assertNotIn("penalty_present", keys)

    def test_the_models_think_end_token_ends_the_thinking_after_an_open_quote(self):
        """upstream 046799b28: the tag spelt in ordinary tokens stays a quote, the model's token ends the thinking."""
        self.assertIsNone(self.svc._think_end_token())          # no such token: the text decides
        self.svc.tok = self.engine.tok = tok = TagTokenizer()
        self.assertEqual(self.svc._think_end_token(), tok.END)
        plain = tok.encode('Quote "</think>" and the marker "')
        self.engine.scripts = [plain + [tok.END] + tok.encode("ok go") + self.engine.scripts[0][-1:]]
        self.engine.script = self.engine.scripts[0]
        out = self.post("/v1/chat/completions", messages=[USER], reasoning_effort="medium")
        message = out["choices"][0]["message"]
        self.assertEqual((message.get("reasoning_content"), message["content"]),
                         ('Quote "</think>" and the marker "', "ok go"))

    def test_only_the_token_of_its_own_ends_a_qwen4_thinking(self):
        """The real model names its tag in ordinary tokens: none of these is the end, whatever stands around it."""
        self.svc.tok = self.engine.tok = tok = TagTokenizer()
        end = self.engine.scripts[0][-1:]
        thinking = "It splits on </think>\n</think>\n```\n</think>\n```\nモデルは</think>を書く"
        answer = "```\n<think>\n</think>\n```\nDone."
        self.engine.scripts = [tok.encode(thinking) + [tok.END] + tok.encode("\n\n" + answer) + end]
        self.engine.script = self.engine.scripts[0]
        message = self.post("/v1/chat/completions", messages=[USER], max_tokens=400)["choices"][0]["message"]
        self.assertEqual((message.get("reasoning_content"), message["content"]), (thinking, answer))
        # the server's own closing (the budget is spent) is written with the token too
        self.engine.scripts = [tok.encode("On </think> I think " * 20) + [tok.END] + end, tok.encode("Sunny.") + end]
        self.engine.turns = 0
        message = self.post("/v1/chat/completions", messages=[USER], max_tokens=600,
                            reasoning_budget_tokens=40)["choices"][0]["message"]
        self.assertTrue(message["reasoning_content"].startswith("On </think> I think On </think>"))
        self.assertEqual(message["content"], "Sunny.")

    def test_chat_completions_without_thinking(self):
        self.engine.scripts = [self.tok.encode("Sunny.", parse_special=True) + self.engine.scripts[0][-1:]]
        self.engine.script = self.engine.scripts[0]
        out = self.post("/v1/chat/completions", messages=[USER], reasoning_effort="none")
        self.assertEqual(self.prompt(), GOLDEN["effort_off"])
        self.assertEqual(out["choices"][0]["message"]["content"], "Sunny.")
        keys = StrataEngine.sampling_keys(self.engine.sampling)
        for want in ("temperature=0.7", "top_p=0.8", "top_k=20", "penalty_present=1.5"):   # the non-thinking set
            self.assertIn(want, keys)

    def test_messages_with_a_budget_between_2k_and_8k(self):
        out = self.post("/v1/messages", messages=[USER], thinking={"type": "enabled", "budget_tokens": 4096})
        self.assertEqual(self.prompt(), GOLDEN["plain"])
        self.assertEqual([b["type"] for b in out["content"]], ["thinking", "text"])
        self.assertEqual(out["content"][1]["text"], "Sunny.")

    def test_health_names_the_levels(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            self.assertEqual(json.loads(r.read())["thinking"],
                             {"levels": ["none", "low", "high", "max"], "default": "high"})


class FlashNextUnchanged(Qwen4Service):
    def test_flash_next_words_are_untouched(self):
        self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        self.assertEqual(effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(budget_effort(4096), {"reasoning_effort": "medium"})
        self.assertFalse(self.flash_next.qwen4)
        self.assertEqual(self.flash_next.thinking, {"levels": ["none", "low", "medium", "high"], "default": "high"})
        self.assertFalse(D.config_is_qwen4({"tokenizer": str(ROOT / "serve")}))

    def test_flash_next_takes_medium_as_medium(self):
        svc = Service(self.engine, self.tok, self.flash_next)
        medium = svc.render_prompt([USER], None, {"reasoning_effort": "medium"})
        high = svc.render_prompt([USER], None, {"reasoning_effort": "high"})
        self.assertNotEqual(medium, high)
        self.assertEqual(high, svc.render_prompt([USER], None, {}))                  # its default, xhigh
        self.assertIn(EFFORT_TEXT["xhigh"], high)
        self.assertNotIn("Reasoning effort is set to", medium)                        # it says nothing at medium


if __name__ == "__main__":
    unittest.main()

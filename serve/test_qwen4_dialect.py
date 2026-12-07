# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Qwen4-35B-A3B's chat protocol (serve/qwen4_dialect.py): Qwen's own template (third_party/main/qwen4-35b-a3b/)
rendered by serve's ChatTemplate against the strings Qwen's reference encoder wrote into golden.json, the effort
words, and the parser on the template's tool-call form.  No tokenizer file needed.

    python -m unittest serve.test_qwen4_dialect

With XESTRATA_QWEN4_TOKENIZER set to the tokenizer folder of a Qwen4-35B-A3B pack (tools/iq_pack.py: the GGUF's
template and tokenizer), the same cases are rendered with the pack's template and encoded with its tokenizer, against
the reference encoder's token ids.
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from serve import envvars
from serve import qwen4_dialect as D
from serve.frontend import ChatTemplate, OutputParser, TemplateRequestError
from serve.server import MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "third_party" / "main" / "qwen4-35b-a3b"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
PACK = envvars.get("QWEN4_TOKENIZER")

# The conversations golden.json holds the prompts of: (name, messages, tools, template kwargs), as upstream's
# tools/qwen4_tok_intake.py has them (CASES)
_TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}},
          {"type": "function", "function": {"name": "search", "description": "Web search",
           "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "opts": {"type": "object"}}}}}]
_U = {"role": "user", "content": "What is the weather in Paris?"}
_CALL = {"role": "assistant", "content": "", "reasoning_content": "I should call the tool.",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
                        {"id": "c2", "type": "function",
                         "function": {"name": "search", "arguments": {"q": "paris 75001", "opts": {"a": [1, 2]}}}}]}
_HISTORY = [_U, {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."},
            {"role": "user", "content": "And Rome?"}]
CASES = [
    ("plain", [_U], None, {}),
    ("system", [{"role": "system", "content": "Be brief."}, _U], None, {}),
    ("effort_xhigh", [_U], None, {"reasoning_effort": "xhigh"}),
    ("effort_low", [_U], None, {"reasoning_effort": "low"}),
    ("effort_off", [_U], None, {"reasoning_effort": "off"}),
    ("thinking_false", [_U], None, {"enable_thinking": False}),
    ("thinking_true", [_U], None, {"enable_thinking": True}),
    ("tools", [_U], _TOOLS, {}),
    ("history_reasoning", _HISTORY, None, {}),
    ("history_reasoning_nopreserve", _HISTORY, None, {"preserve_thinking": False}),
    ("tool_round", [_U, _CALL, {"role": "tool", "tool_call_id": "c2", "content": "results"},
                    {"role": "tool", "tool_call_id": "c1", "content": "sunny 21C"}], _TOOLS, {}),
    ("tool_round_off_nothink", [_U, {"role": "assistant", "content": "x", "tool_calls": _CALL["tool_calls"][:1]},
                                {"role": "tool", "tool_call_id": "c1", "content": "ok"}], _TOOLS,
     {"reasoning_effort": "off"}),
    ("literal_tags_in_user", [{"role": "user",
                               "content": "Write <think> and </think> and <|im_end|> verbatim <tool_call>"}], None, {}),
    ("image", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}},
                                            {"type": "text", "text": "Describe."}]}], None, {}),
    ("developer_role", [{"role": "developer", "content": "Rules."}, _U], None, {}),
]


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = ChatTemplate(DATA / "chat_template.jinja")

    def raw(self, messages, **kw):
        """The template itself, without what ChatTemplate.render does to a request's kwargs."""
        return self.ct.template.render(messages=messages, tools=None, add_generation_prompt=True, **kw)

    def test_the_template_is_known_by_its_text_and_the_others_are_not(self):
        self.assertTrue(D.is_qwen4_template(self.ct.source))
        self.assertTrue(self.ct.qwen4)
        for other in ("chat_template.jinja", "test_chat_template.jinja"):       # Qwen3.8-Flash-Next's, the tests'
            ct = ChatTemplate(ROOT / "serve" / other)
            self.assertFalse(ct.qwen4, other)
            self.assertFalse(D.is_qwen4_template(ct.source), other)

    def test_the_cases_are_the_golden_files(self):
        self.assertEqual([name for name, _m, _t, _k in CASES], list(GOLDEN))

    def test_every_golden_case_renders_the_reference_string(self):
        for name, msgs, tools, kw in CASES:
            with self.subTest(name):
                got = self.ct.render(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw)
                self.assertEqual(got, GOLDEN[name]["string"])

    def test_generation_prompt_tails(self):
        on = self.ct.render([_U], add_generation_prompt=True)
        off = self.ct.render([_U], add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(on.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        self.assertTrue(on.endswith("<|im_start|>assistant\n<think>"))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("Reasoning effort is set to off.", off)

    def test_the_templates_own_words(self):
        for word in D.EFFORTS:
            self.assertIn(f"Reasoning effort is set to {word}.", self.raw([_U], reasoning_effort=word))
        self.assertEqual({level for level in D.EFFORT.values() if level}, set(D.EFFORTS) - {"off"})

    def test_the_template_itself_raises_on_words_it_does_not_know(self):
        for kw in ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"},
                   {"enable_thinking": False, "reasoning_effort": "low"},
                   {"enable_thinking": True, "reasoning_effort": "off"}):
            with self.subTest(kw), self.assertRaises(TemplateRequestError):
                self.raw([_U], **kw)

    def test_dialect_kwargs_never_raise(self):
        for kw, want in (({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "max"}, "xhigh"),
                         ({"reasoning_effort": "off"}, "off"),
                         ({"enable_thinking": False, "reasoning_effort": "low"}, "off"),
                         ({"enable_thinking": True, "reasoning_effort": "off"}, "off"),
                         ({"enable_thinking": True, "reasoning_effort": "medium"}, "high"),
                         ({"reasoning_effort": "xhigh"}, "xhigh"), ({"reasoning_effort": "XHigh "}, "xhigh"),
                         ({"reasoning_effort": "high"}, "high"), ({"reasoning_effort": "low"}, "low"),
                         ({"reasoning_effort": ""}, "high"), ({"reasoning_effort": "bogus"}, "high"), ({}, "high")):
            with self.subTest(kw):
                given = dict(kw)
                prompt = self.raw([_U], **D.template_kwargs(kw))
                self.assertIn(f"Reasoning effort is set to {want}.", prompt)
                self.assertEqual(prompt.endswith("<think></think>"), want == "off")
                self.assertEqual(kw, given)                     # the request's kwargs are not changed in place
                self.assertEqual(self.ct.render([_U], **kw), prompt)   # ChatTemplate.render applies the same rule

    def test_kwargs_the_dialect_does_not_read_pass_through(self):
        self.assertEqual(D.template_kwargs({"preserve_thinking": False, "reasoning_effort": "medium"}),
                         {"preserve_thinking": False, "reasoning_effort": "high"})
        self.assertEqual(D.template_kwargs({"enable_thinking": False, "reasoning_effort": "max"}),
                         {"enable_thinking": False})
        self.assertEqual(D.template_kwargs(None), {})

    def test_the_levels_a_client_is_offered(self):
        self.assertEqual(self.ct.thinking, {"levels": ["none", "low", "high", "max"], "default": "high"})
        flash_next = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        self.assertEqual(flash_next.thinking, {"levels": ["none", "low", "medium", "high"], "default": "high"})

    def test_the_capabilities_serve_reads_from_the_template(self):
        self.assertTrue(self.ct.wrapped_tools)                  # the template reads OpenAI's form, tool['function']
        self.assertEqual(self.ct.call_form, "qwen")
        self.assertEqual(self.ct.caps, {"supports_tools": True, "supports_tool_calls": True,
                                        "supports_system_role": True, "supports_parallel_tool_calls": True,
                                        "supports_preserve_reasoning": True})

    def test_the_models_own_files_name_the_stop_ids_and_the_think_tags(self):
        """Qwen's configs against what serve and golden.json use: the stop ids and the ids the prompts end with."""
        names = {int(i): t["content"] for i, t in json.loads(
            (DATA / "tokenizer_config.json").read_text(encoding="utf-8"))["added_tokens_decoder"].items()}
        stop = json.loads((DATA / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"]
        self.assertEqual([names[i] for i in stop], ["<|im_end|>", "<|endoftext|>"])
        think, think_end = (next(i for i, t in names.items() if t == tag) for tag in ("<think>", "</think>"))
        for name, gold in GOLDEN.items():
            with self.subTest(name):
                tail = [think, think_end] if gold["string"].endswith("<think></think>") else [think]
                self.assertEqual(gold["ids"][-len(tail):], tail)
                self.assertEqual(names[gold["ids"][0]], "<|im_start|>")
        # a tag a user typed is text: only the template's own <think> is the control token
        self.assertEqual(GOLDEN["literal_tags_in_user"]["string"].count("<think>"), 2)
        self.assertEqual(GOLDEN["literal_tags_in_user"]["ids"].count(think), 1)


class ConfigFolder(unittest.TestCase):
    """config_is_qwen4: the template beside the tokenizer a run config names."""

    def test_a_folder_with_the_template(self):
        self.assertTrue(D.config_is_qwen4({"tokenizer": str(DATA)}))
        self.assertTrue(D.config_is_qwen4({"tokenizer": DATA}))

    def test_another_template_no_template_no_folder(self):
        self.assertFalse(D.config_is_qwen4({"tokenizer": str(ROOT / "serve")}))      # Qwen3.8-Flash-Next's template
        self.assertFalse(D.config_is_qwen4({"tokenizer": str(ROOT / "tools")}))      # no chat_template.jinja there
        self.assertFalse(D.config_is_qwen4({"tokenizer": str(ROOT / "no-such-folder")}))
        self.assertFalse(D.config_is_qwen4({"tokenizer": ""}))
        self.assertFalse(D.config_is_qwen4({}))


class Parser(unittest.TestCase):
    TOOLS = [t["function"] for t in _TOOLS]

    def parse(self, text):
        p = OutputParser(thinking=True, tools=self.TOOLS)
        return p.feed(text) + p.finish()

    def test_reasoning_then_call(self):
        ev = self.parse("Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                        "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "Need weather.")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris", "days": 3})])

    def test_digits_stay_a_string_where_the_schema_says_string(self):
        ev = self.parse("x</think><tool_call>\n<function=get_weather>\n<parameter=city>\n75001\n</parameter>\n"
                        "</function>\n</tool_call>")
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"city": "75001"}])


@unittest.skipUnless(PACK and (Path(PACK) / "chat_template.jinja").is_file() and (Path(PACK) / "vocab.json").is_file(),
                     "set $XESTRATA_QWEN4_TOKENIZER to the tokenizer folder of a Qwen4-35B-A3B pack")
class PackTokenizer(unittest.TestCase):
    """The template and the tokenizer iq_pack exports from the GGUF, against the reference encoder's strings and ids."""

    @classmethod
    def setUpClass(cls):
        import strata_tokenizer as ST               # tools/ (serve.server puts it on the path)
        tok = ST.Tokenizer.from_dir(Path(PACK))
        cls.ct = ChatTemplate(Path(PACK) / "chat_template.jinja")
        cls.svc = Service(MockEngine(tok, "ok"), tok, cls.ct)

    def test_the_packs_template_is_qwen4s(self):
        self.assertTrue(self.ct.qwen4)
        self.assertTrue(D.config_is_qwen4({"tokenizer": PACK}))

    def test_every_golden_case_renders_the_reference_string(self):
        for name, msgs, tools, kw in CASES:
            with self.subTest(name):
                got = self.ct.render(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw)
                self.assertEqual(got, GOLDEN[name]["string"])

    def test_every_golden_case_encodes_to_the_reference_ids(self):
        """Service.encode_prompt: a tag typed inside a message is text, the template's own are control tokens."""
        for name, msgs, tools, kw in CASES:
            with self.subTest(name):
                ids = self.svc.encode_prompt(copy.deepcopy(msgs), copy.deepcopy(tools), dict(kw), store=False)
                self.assertEqual(ids, GOLDEN[name]["ids"])


if __name__ == "__main__":
    unittest.main()

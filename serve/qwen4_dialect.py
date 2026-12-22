# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Qwen4-35B-A3B's chat protocol, as serve needs it (upstream a0a042d26, ead77d885, 2a1cf5423).

The model is known by its chat template, the one iq_pack exports from the GGUF into the pack's tokenizer folder
(third_party/main/qwen4-35b-a3b/chat_template.jinja is Qwen's own, which renders the same prompts), never by the
model's name.  What differs from the Qwen3.8-Flash-Next template serve already knows:

  * Effort words are `xhigh`, `high`, `low` and `off` (default `high`).  The template writes `Reasoning effort is
    set to <word>.` as the first system turn at every level and raises on anything else: `medium` and `max` are
    errors, and so is `enable_thinking=false` with a level other than `off` (or `enable_thinking=true` with `off`).
    Flash-Next's template takes `medium` and reads `high` as `xhigh`: `EFFORT` below is the Qwen4 map, and
    `template_kwargs` applies it to what a request carries (frontend.ChatTemplate.render).
  * Thinking on ends the generation prompt with `<think>` (no newline), off with `<think></think>`.  History turns
    are `<think>REASONING</think>CONTENT` with no newlines; with the effort off and no reasoning the turn is
    `<think></think>CONTENT`.
  * `preserve_thinking` (default true) keeps the reasoning of earlier turns; false keeps only the reasoning on and
    after the last user turn.
  * Tool calls are the Qwen3-coder XML serve's OutputParser already reads; a tool result is its own turn
    `<|im_start|>tool\\n...\\n<|im_end|>`, not a user turn with `<tool_response>`.
  * Stop ids are <|im_end|> 248046 and <|endoftext|> 248044 (server.EOS_IDS, the same as Flash-Next's).  The model
    card's sampling is server.MODEL_CARD_SAMPLING's "qwen4exp_q4_lite" set.
"""
from __future__ import annotations

from pathlib import Path

SIGNATURE = "Reasoning effort is set to"            # the system turn every Qwen4 prompt starts with (template source)
CALL_FORM = "<function={function-name}>"            # the template's own example of a call (Flash-Next's has another)
EFFORTS = ("xhigh", "high", "low", "off")           # the words the template takes

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}

#: What closes the thinking when the server does it (its budget is spent, the loop guard, an answer asked for now).
#: The template writes `<think>` + the reasoning + `</think>` + the answer with no line break around the tag; the Qwen
#: form's "\n</think>\n\n" left the engine holding tokens the next turn's history never renders, so that turn read
#: the whole reply again (upstream 0.2.37).
REASONING_CLOSE = "</think>"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.</think>"


def is_qwen4_template(source: str) -> bool:
    """True for the Qwen4 template: the effort header and the Qwen3-coder tool-call example together (Flash-Next's
    serve/chat_template.jinja has the first and not the second)."""
    return SIGNATURE in source and CALL_FORM in source


def config_is_qwen4(cfg: dict) -> bool:
    """True when the chat template beside the tokenizer a run config names ("tokenizer": the pack's tokenizer folder)
    is Qwen4's.  For what is decided before the server reads the template (the engine's arguments); a config that
    names no folder, or a folder without a template, is not Qwen4's."""
    folder = cfg.get("tokenizer")
    if not folder:
        return False
    try:
        return is_qwen4_template((Path(str(folder)) / "chat_template.jinja").read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return False


def template_kwargs(kwargs: dict) -> dict:
    """A request's kwargs made safe for the template, which raises on a word it does not know and on a conflicting
    pair: `medium` and `max` are mapped like a client's word (high, xhigh; a word that is none of them is the
    default, high), `reasoning_effort: off` becomes `enable_thinking: False`, and `enable_thinking: False` wins over
    a level.  (A request's own `off` is `enable_thinking: False` before it comes here, frontend.effort_kwargs, which
    is what the server reads to know whether the reply starts inside `<think>`.)"""
    out = dict(kwargs or {})
    eff = out.get("reasoning_effort")
    if eff is not None:
        level = EFFORT.get(str(eff).strip().lower(), "high")
        if level is None:
            out.pop("reasoning_effort")
            out["enable_thinking"] = False
        else:
            out["reasoning_effort"] = level
    if out.get("enable_thinking") is False:
        out.pop("reasoning_effort", None)
    return out

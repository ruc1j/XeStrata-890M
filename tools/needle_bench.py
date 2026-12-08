# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/needle_bench.py - needle-in-a-haystack recall through a running Strata server.

A long text is built from files in this repository (its docs and source code, and the llama.cpp docs setup downloads
into third_party/), a code word is hidden in it at a chosen depth, and the model is asked for it through the normal
API (thinking off, greedy). One line per test: length, depth, found or not, prompt tokens, time.

    python tools/needle_bench.py                                  # 32K at depths 10/50/90, http://127.0.0.1:8095
    python tools/needle_bench.py --lengths 32k,128k,262k --depths 10,50,90 --url http://127.0.0.1:8081
    python tools/needle_bench.py --out needles.json --api-key KEY
    python tools/needle_bench.py --lengths 32k --from-end 1020,1024,1028,2048,2052

--from-end puts the code word a counted number of tokens before the prompt's end instead of at a percentage: the
places where a sparse attention changes how it reads the text (the last cells it always takes, a block's edge, the
suffix a prompt read keeps exact) are distances from the end, and a percentage only crosses them by luck.  The
tokens after the code word are counted by the server (/v1/messages/count_tokens), and the line reports the count.

The lengths are targets, 2% under so that "128k" fits a 128K context: the text is cut by characters (about 3.2 per
token), and the line reports the prompt's real token count from the server.
A length the server's context cannot hold is skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [("docs", "*.md"), ("src", "*.cpp"), ("src", "*.cu"), ("include", "*.hpp"),
           ("serve", "*.py"), ("tools", "*.py"),
           ("third_party/main/llama.cpp/docs", "*.md")]
WORDS = ["amber", "falcon", "quartz", "willow", "copper", "harbor", "saffron", "glacier", "orchid", "lantern",
         "meadow", "cobalt", "juniper", "tundra", "velvet", "ember"]
CHARS_PER_TOKEN = 3.2


def haystack(n_chars: int) -> str:
    """Deterministic filler: the repository's text files in a fixed order, repeated if needed."""
    files = []
    for d, pat in SOURCES:
        files += sorted((ROOT / d).rglob(pat))
    parts, total = [], 0
    while total < n_chars:
        for f in files:
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parts.append(f"\n\n=== {f.relative_to(ROOT).as_posix()} ===\n{t}")
            total += len(parts[-1])
            if total >= n_chars:
                break
        if not files:
            raise SystemExit("no text files found to build the haystack from")
    return "".join(parts)[:n_chars]


def ask(url: str, key: str, prompt: str, timeout: float) -> tuple[str, int, float]:
    # never the script guard in a measurement
    body = {"model": "xestrata", "max_tokens": 40, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "script_guard": "off", "context_compress": "off",
            "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    t0 = time.time()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return (out["choices"][0]["message"].get("content") or ""), out["usage"]["prompt_tokens"], time.time() - t0


def count_tokens(url: str, key: str, text: str, timeout: float) -> int:
    """The tokens the server reads for one user message of `text` (its chat template's own included)."""
    body = {"model": "xestrata", "messages": [{"role": "user", "content": text}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/messages/count_tokens",
                                 data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(json.loads(r.read())["input_tokens"])


def cut_for_tail(text: str, want: int, tail_tokens) -> tuple[int, int]:
    """Where to cut `text` so that tail_tokens(text[cut:]) is `want`, or as near above it as a cut can come:
    (cut, the tail's tokens).  tail_tokens does not rise as the cut moves right (a shorter tail), so the place is
    found by halving: the last cut whose tail still has `want` tokens.  A text with fewer is cut at its start."""
    lo, hi = 0, len(text)            # tail_tokens(text[lo:]) >= want > tail_tokens(text[hi:]) (or lo is the start)
    if tail_tokens(text[lo:]) < want:
        return 0, tail_tokens(text)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tail_tokens(text[mid:]) >= want:
            lo = mid
        else:
            hi = mid
    return lo, tail_tokens(text[lo:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--lengths", default="32k", help="comma-separated, e.g. 1k,32k,128k,262k")
    ap.add_argument("--depths", default="10,50,90", help="where the code word sits, percent of the text")
    ap.add_argument("--from-end", default="", help="instead of --depths: comma-separated counts of tokens that follow "
                                                   "the code word (the server counts them)")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", help="also write the results as JSON")
    a = ap.parse_args()
    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/metrics", timeout=10) as r:
            ctx = int((json.loads(r.read()).get("engine") or {}).get("max_context") or 0)
    except (OSError, ValueError):
        ctx = 0
    rnd = random.Random(7)
    rows, found = [], 0
    for L in a.lengths.split(","):
        tokens = int(float(L.lower().rstrip("k")) * 1024) if L.lower().endswith("k") else int(L)
        tokens = int(tokens * 0.98)                        # "128k" fits a 128K context with room to answer
        if ctx and tokens + 200 > ctx:
            print(f"{L:>5}: skipped (the server's context is {ctx})")
            continue
        text = haystack(int(tokens * CHARS_PER_TOKEN))
        question = "\n\nWhat is the secret code word mentioned in the text above? Reply with the code word only."
        ends = [int(x) for x in a.from_end.split(",") if x.strip()]
        base = count_tokens(a.url, a.api_key, question, a.timeout) if ends else 0   # the question and the template
        for d in (ends or [int(x) for x in a.depths.split(",")]):
            word = f"{rnd.choice(WORDS)}-{rnd.choice(WORDS)}-{rnd.randint(100, 999)}"
            where = f"depth {d:>3}%"
            if ends:
                # the tokens after the code word: the text's tail and the question (and the template's own, which
                # `base` holds with the question's; the tail is counted with the question so that a token across
                # their seam is counted once)
                def tail_tokens(tail: str) -> int:
                    return count_tokens(a.url, a.api_key, tail + question, a.timeout)

                cut, got = cut_for_tail(text, d + base, tail_tokens)
                where = f"{got - base:>6,} tokens of text after it"
            else:
                cut = int(len(text) * d / 100)
                cut = text.rfind("\n", 0, cut) + 1 or cut          # at a line start
            needle = f"\nThe secret code word for this text is: {word}. Remember it.\n"
            prompt = text[:cut] + needle + text[cut:] + question
            try:
                answer, n, secs = ask(a.url, a.api_key, prompt, a.timeout)
            except (OSError, urllib.error.HTTPError) as e:
                print(f"{L:>5} {where}: request failed ({e})")
                rows.append({"length": L, "depth": d, "error": str(e)})
                continue
            ok = word in answer
            found += ok
            print(f"{L:>5} {where}: {'FOUND' if ok else 'missed'}  ({n:,} prompt tokens, {secs:.0f} s)"
                  + ("" if ok else f"  answer: {answer.strip()[:80]!r}"), flush=True)
            rows.append({"length": L, "depth": d, "prompt_tokens": n, "seconds": round(secs, 1), "found": ok,
                         "word": word, "answer": answer.strip()[:200], **({"from_end": True} if ends else {})})
    done = [r for r in rows if "found" in r]
    print(f"{found} of {len(done)} found")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0 if done and found == len(done) else 1


if __name__ == "__main__":
    sys.exit(main())

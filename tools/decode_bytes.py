#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/decode_bytes.py - the weight bytes one decode step reads, by role, from a model's GGUF.

    python tools/decode_bytes.py --gguf model-00001-of-00002.gguf [--tok-s 36.6] [--gb-s 80]

A decode step (one token, no drafts) reads every weight it multiplies once: all of the dense tensors, and of a
layer's routed experts only the ones the router picks (`expert_used_count` of `expert_count`).  Where the GPU has
the arithmetic to spare, the step's time is those bytes over the rate the memory delivers them at, so the count says
what a smaller quantization of which tensors can buy, and how close a measured speed is to the memory's rate.

Counted per role, as the file stores them (the GGUF's own types):

  routed experts     blk.N.ffn_{gate,up,down}_exps.weight, times expert_used_count / expert_count
  shared expert      blk.N.ffn_*_shexp.weight
  attention          blk.N.attn_*, blk.N.ssm_*, blk.N.indexer.* (the attention and the recurrent mixers' projections)
  hyper-connection   blk.N.hc_*, output_hc_*
  output head        output.weight
  other              the rest of the trunk (the routers, the PLE's small tensors, vectors)

Not counted: the token embedding and the n-gram table (a row or a few a token), an in-file MTP block (the layers from
`block_count - nextn_predict_layers` on: a draft reads it, not the step), the K/V and the recurrent state the step
reads (they grow with the context), and the activations.  An engine that keeps a tensor in another form than the
file's (a BF16 copy of a Q8_0 projection, say) reads that form's bytes instead.

`--tok-s`: a measured decode speed without drafts; prints the rate those bytes were read at.  `--gb-s`: a memory
rate; prints the step time and the speed that rate allows.  The published layout and the trunk view
(tools/qwen4_split_gguf.py) give the same count.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
from qwen4_split_gguf import SplitError, shard_paths  # noqa: E402

ROLES = ("routed experts", "shared expert", "attention", "hyper-connection", "output head", "other")
TABLES = ("token_embd.weight", "per_layer_token_embd.weight")
_BLOCK = re.compile(r"^blk\.(\d+)\.(.+)$")


def role_of(name: str) -> str:
    m = _BLOCK.match(name)
    rest = m.group(2) if m else name
    if re.match(r"ffn_(gate|up|down)_exps\.", rest):
        return "routed experts"
    if "_shexp." in rest:
        return "shared expert"
    if rest.startswith("hc_") or name.startswith("output_hc_"):
        return "hyper-connection"
    if rest.startswith(("attn_", "ssm_", "indexer.")):
        return "attention"
    if name == "output.weight":
        return "output head"
    return "other"


def count(first: pathlib.Path) -> dict:
    """{"bytes": {role: bytes a step reads}, "experts": (used, of), "trunk": layers, "mtp": tensors left out,
    "types": {role: {type name: bytes}}} for the model whose shard 1 is `first`."""
    files = [G.GGUFFile(p) for p in shard_paths(first)]
    meta = files[0].metadata
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        raise ValueError("%s has no general.architecture (give the model's shard 1)" % first.name)
    blocks, n_mtp = meta.get(arch + ".block_count"), meta.get(arch + ".nextn_predict_layers", 0)
    if type(blocks) is not int or type(n_mtp) is not int or not 0 <= n_mtp < blocks:
        raise ValueError("%s.block_count = %r with nextn_predict_layers = %r" % (arch, blocks, n_mtp))
    of, used = meta.get(arch + ".expert_count", 0), meta.get(arch + ".expert_used_count", 0)
    out = {r: 0.0 for r in ROLES}
    types: dict = {r: {} for r in ROLES}
    left = 0
    for g in files:
        for t in g.tensors:
            if t.name in TABLES:
                continue
            m = _BLOCK.match(t.name)
            if m and int(m.group(1)) >= blocks - n_mtp:
                left += 1
                continue
            stored = t.expected_bytes()
            if stored is None:
                raise ValueError("%s is %s, a type this tree has no block size for" % (t.name, t.type_name))
            size = float(stored)
            role = role_of(t.name)
            if role == "routed experts":
                if type(of) is not int or type(used) is not int or not 0 < used <= of:
                    raise ValueError("%s has routed experts, but %s.expert_used_count = %r of expert_count = %r"
                                     % (first.name, arch, used, of))
                size = size * used / of
            out[role] += size
            types[role][t.type_name] = types[role].get(t.type_name, 0.0) + size
    return {"bytes": out, "experts": (used, of), "trunk": blocks - n_mtp, "mtp": left, "types": types}


def report(c: dict, tok_s: float | None, gb_s: float | None) -> str:
    total = sum(c["bytes"].values())
    lines = []
    for role in ROLES:
        b = c["bytes"][role]
        if b == 0:
            continue
        kinds = ", ".join("%s %.0f" % (k, v / 1e6) for k, v in sorted(c["types"][role].items(), key=lambda kv: -kv[1]))
        lines.append("%-17s %8.1f MB  %5.1f%%   %s" % (role, b / 1e6, 100.0 * b / total, kinds))
    lines.append("%-17s %8.1f MB" % ("a decode step", total / 1e6))
    used, of = c["experts"]
    notes = ["%d layers" % c["trunk"]]
    if of:
        notes.append("%d of %d routed experts a layer" % (used, of))
    if c["mtp"]:
        notes.append("%d tensors of an in-file MTP block left out" % c["mtp"])
    lines.append("(" + "; ".join(notes) + "; GGUF types and MB after each role)")
    if tok_s:
        lines.append("at %.1f tok/s a step takes %.1f ms: the bytes were read at %.1f GB/s"
                     % (tok_s, 1000.0 / tok_s, total / 1e9 * tok_s))
    if gb_s:
        lines.append("at %.1f GB/s the bytes take %.1f ms: %.1f tok/s at most without drafts"
                     % (gb_s, total / 1e6 / gb_s, gb_s * 1e9 / total))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1 (the other shards are found beside it)")
    ap.add_argument("--tok-s", type=float, help="a measured decode speed without drafts")
    ap.add_argument("--gb-s", type=float, help="a memory rate in GB/s")
    a = ap.parse_args(argv)
    for v in (a.tok_s, a.gb_s):
        if v is not None and not v > 0:
            ap.error("--tok-s and --gb-s take a positive number")
    try:
        c = count(pathlib.Path(a.gguf).absolute())
    except (SplitError, ValueError, OSError) as e:
        print("decode_bytes: %s" % e, file=sys.stderr)
        return 1
    print(report(c, a.tok_s, a.gb_s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

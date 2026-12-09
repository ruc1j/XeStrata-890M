#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/qwen4_output_head.py - one Qwen4-35B-A3B build's output head written into another build's file.

    cp --reflink=auto model-trunk40.gguf model-ja-trunk40.gguf
    python tools/qwen4_output_head.py --donor other-00001-of-00002.gguf --gguf model-ja-trunk40.gguf

The output head is four tensors: `output.weight` (the vocabulary's rows) and the output hyper-connection's
`output_hc_norm.weight`, `output_hc_down.weight` and `output_hc_up.weight`.  A derivative that changes how the model
picks its tokens - one that keeps other languages out of Japanese answers, say - holds its change in them, so they
carry over to a build that quantizes the rest of the model otherwise: the donor's head, this file's trunk.

The file given as --gguf is changed in place, so give it a copy (the example's `cp`; on a file system that shares
blocks the copy costs only the head's bytes).  It can be the published shard 1 or the trunk view of
tools/qwen4_split_gguf.py; so can the donor.  Each tensor keeps this file's type and place:

  the same type in both      the donor's bytes
  a float type in this file  the donor's values (F32, F16, BF16 or Q8_0), rounded to nearest-even into that type

Anything else is refused: the two builds must hold `output.weight` in the same type (Q6_K in Enpitsu-JA, Unsloth's
UD-IQ4_XS and GSQ-RCO's Q2_K_XL, IQ3_XXS and IQ3_S; GSQ-RCO's IQ2_S holds Q5_K).  Build the pack (tools/iq_pack.py)
after this, or again: it keeps its own copies of the three small tensors.  --dry-run prints what would be written and
changes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

HEAD = ("output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")
FLOAT = ("F32", "F16", "BF16")
VOCAB_KEY = "tokenizer.ggml.tokens"


class HeadError(Exception):
    pass


def find(g: G.GGUFFile, name: str) -> G.TensorInfo:
    for t in g.tensors:
        if t.name == name:
            return t
    raise HeadError("%s holds no %s" % (g.path.name, name))


def read(g: G.GGUFFile, t: G.TensorInfo) -> bytes:
    size = t.expected_bytes()
    if size is None:
        raise HeadError("%s in %s is %s, a type this tree has no block size for" % (t.name, g.path.name, t.type_name))
    with g.path.open("rb") as fh:
        fh.seek(g.data_start + t.offset)
        data = fh.read(size)
    if len(data) != size:
        raise HeadError("%s ends inside %s" % (g.path.name, t.name))
    return data


def values(type_name: str, data: bytes) -> np.ndarray:
    """A float tensor's or a Q8_0 tensor's values as float32."""
    if type_name == "F32":
        return np.frombuffer(data, np.float32)
    if type_name == "F16":
        return np.frombuffer(data, np.float16).astype(np.float32)
    if type_name == "BF16":
        return (np.frombuffer(data, np.uint16).astype(np.uint32) << 16).view(np.float32)
    if type_name == "Q8_0":                         # blocks of an F16 scale and 32 int8
        blocks = np.frombuffer(data, np.uint8).reshape(-1, 34)
        scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        return (scale * blocks[:, 2:].view(np.int8).astype(np.float32)).ravel()
    raise HeadError("%s values are not read" % type_name)


def stored(type_name: str, x: np.ndarray) -> bytes:
    """float32 values in a float type, rounded to nearest-even (tools/iq_pack.py's and the engine loader's rounding)."""
    x = np.ascontiguousarray(x, np.float32)
    if type_name == "F32":
        return x.tobytes()
    if type_name == "F16":
        return x.astype(np.float16).tobytes()
    u = x.view(np.uint32).astype(np.uint64)         # BF16: the upper half of the F32
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def plan(donor: G.GGUFFile, target: G.GGUFFile) -> list[dict]:
    """One entry per head tensor: {"name", "offset" (in the target file), "data", "how", "from", "to"}."""
    a, b = donor.metadata.get(VOCAB_KEY), target.metadata.get(VOCAB_KEY)
    if a is not None and b is not None and a != b:
        raise HeadError("the two files' vocabularies differ: the donor's rows are not this file's tokens")
    out = []
    for name in HEAD:
        s, d = find(donor, name), find(target, name)
        if list(s.shape) != list(d.shape):
            raise HeadError("%s is %s in the donor and %s in %s" % (name, s.shape, d.shape, target.path.name))
        data = read(donor, s)
        if s.type_name == d.type_name:
            how = "the donor's bytes"
        elif d.type_name in FLOAT and s.type_name in FLOAT + ("Q8_0",):
            data = stored(d.type_name, values(s.type_name, data))
            how = "%s values rounded to %s" % (s.type_name, d.type_name)
        else:
            raise HeadError("%s is %s in the donor and %s in %s: only the same type, or a float type in the file "
                            "written, carries over" % (name, s.type_name, d.type_name, target.path.name))
        if len(data) != d.expected_bytes():
            raise HeadError("%s: %d bytes for a place of %s" % (name, len(data), d.expected_bytes()))
        out.append({"name": name, "offset": target.data_start + d.offset, "data": data, "how": how,
                    "from": s.type_name, "to": d.type_name, "old": read(target, d)})
    return out


def write(donor_path: pathlib.Path, target_path: pathlib.Path, dry_run: bool = False) -> list[dict]:
    todo = plan(G.GGUFFile(donor_path), G.GGUFFile(target_path))
    if not dry_run:
        with target_path.open("r+b") as fh:
            for t in todo:
                fh.seek(t["offset"])
                fh.write(t["data"])
    return todo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--donor", required=True, type=pathlib.Path, help="the GGUF whose output head is taken")
    ap.add_argument("--gguf", required=True, type=pathlib.Path, help="the GGUF written in place (give a copy)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be written; change nothing")
    a = ap.parse_args(argv)
    if a.donor.resolve() == a.gguf.resolve():
        print("qwen4_output_head: --donor and --gguf are the same file", file=sys.stderr)
        return 2
    try:
        todo = write(a.donor, a.gguf, a.dry_run)
    except (HeadError, ValueError, OSError) as e:
        print("qwen4_output_head: %s" % e, file=sys.stderr)
        return 1
    for t in todo:
        same = " (already the same bytes)" if t["data"] == t["old"] else ""
        print("%-24s %-5s %12d bytes  %s, sha256 %s%s" % (
            t["name"], t["to"], len(t["data"]), t["how"], hashlib.sha256(t["data"]).hexdigest()[:16], same))
    print("%s: %s" % (a.gguf.name, "nothing written (--dry-run)" if a.dry_run else "the output head written"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

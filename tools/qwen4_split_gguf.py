#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/qwen4_split_gguf.py - a trunk-view GGUF for Qwen4-35B-A3B, from the published llama.cpp file.

The published file is llama.cpp's layout: `block_count` 41 (40 trunk layers + the in-file MTP block `blk.40`) and
merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  The engine's qwen4exp layout wants the trunk
alone, with those tensors apart.  This tool writes one GGUF that is exactly that (upstream Strata #7774's tool, on
this tree's own GGUF reader: no gguf-py, and no tensor is held in memory):

  * `qwen4exp.block_count` = trunk (block_count - nextn_predict_layers), and `nextn_predict_layers` is dropped;
    the per-layer arrays (`attention.compress_ratios`, `attention.recurrent_layers` and any other `qwen4exp.` array
    with one entry per block) are cut to the trunk, so the engine's geometry check reads 40 and every layer keeps
    its GDN/QSA kind.  Every other key is copied byte for byte.
  * the merged tensors are split along the output dimension (GGUF ne1) in llama.cpp's order
    (src/models/qwen4exp.cpp `create_merged`): qkv then gate, beta then alpha, down then inject.  A quantized row
    is self-contained - Q8_0/Q5_K/Q4_K/IQ4_XS all block along ne0 - so the parts are byte-exact slices of the
    source rows, not a re-quantization.
  * `blk.<trunk>.*` (the MTP block) and `per_layer_token_embd.weight` (the n-gram table) are left out: the former
    is a separate drafter, the latter is read from the original file with `--ple-gguf`.

    python tools/qwen4_split_gguf.py --gguf model-00001-of-00002.gguf --out model-trunk40.gguf

`--gguf` is the model's shard 1; the other shards are found beside it and their trunk tensors go into the output
too.  A build whose n-gram table is a file of its own name (ISTA-DASLab's GSQ-RCO GGUFs keep one table for every
build in `ngram/`) needs no copy of the table beside it: the shards that are there are taken when the table is the
one tensor they lack.  The output is a normal single-shard GGUF.  Use it as `--native` and `--native-dense-gguf`;
`--ple-gguf` names the file that holds `per_layer_token_embd.weight` (the tool prints which shard it is, or that it
is in none of them).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import struct
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

ARCH = "qwen4exp"
PLE = "per_layer_token_embd.weight"
COPY_CHUNK = 64 << 20
# GGUF metadata value type -> struct format
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_INT_TYPES = (0, 1, 2, 3, 4, 5, 10, 11)
T_STRING, T_ARRAY = 8, 9


class SplitError(Exception):
    """The file cannot be turned into a trunk view; the message says why."""


def scan_kv(path: pathlib.Path) -> tuple[int, list[dict[str, Any]]]:
    """The metadata records of a GGUF v3 header as byte spans, so a record that does not change is copied as it is
    (gguf_reader.GGUFFile gives the values, not their types).  Returns (the number of tensors, the records): each is
    {key, type, start, end} with `elem`, `count` and `items` (the first element's offset) for an array."""
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)

        def take(n: int) -> bytes:
            raw = f.read(n)
            if len(raw) != n:
                raise SplitError("%s: the header ends early" % path.name)
            return raw

        def skip_str() -> None:
            (n,) = struct.unpack("<Q", take(8))
            if n > size:
                raise SplitError("%s: a string in the header is longer than the file" % path.name)
            f.seek(n, 1)

        def skip_scalar(t: int, count: int = 1) -> None:
            if t == T_STRING:
                for _ in range(count):
                    skip_str()
            elif t in _SCALAR:
                f.seek(struct.calcsize(_SCALAR[t]) * count, 1)
            else:
                raise SplitError("%s: unknown metadata value type %d" % (path.name, t))

        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", take(24))
        if magic != G.GGUF_MAGIC or version != 3:
            raise SplitError("%s: not a GGUF v3 file" % path.name)
        if n_kv * 12 > size:
            raise SplitError("%s: %d metadata entries cannot fit in the file" % (path.name, n_kv))
        records = []
        for _ in range(n_kv):
            start = f.tell()
            (n,) = struct.unpack("<Q", take(8))
            if n > size:
                raise SplitError("%s: a key in the header is longer than the file" % path.name)
            rec: dict[str, Any] = {"key": take(n).decode("utf-8", "replace"), "start": start}
            (rec["type"],) = struct.unpack("<I", take(4))
            if rec["type"] == T_ARRAY:
                rec["elem"], rec["count"] = struct.unpack("<IQ", take(12))
                rec["items"] = f.tell()
                if rec["elem"] == T_ARRAY or rec["count"] > size:
                    raise SplitError("%s: %s is an array this tool cannot read" % (path.name, rec["key"]))
                skip_scalar(rec["elem"], rec["count"])
            else:
                skip_scalar(rec["type"])
            rec["end"] = f.tell()
            if rec["end"] > size:
                raise SplitError("%s: the header ends early" % path.name)
            records.append(rec)
    return n_tensors, records


def table_alone_missing(have: list[pathlib.Path]) -> bool:
    """Whether the shards in `have` hold every tensor of their set but the n-gram table (split.tensors.count)."""
    try:
        files = [G.GGUFFile(p) for p in have]
    except (OSError, ValueError):
        return False
    total = files[0].metadata.get("split.tensors.count") if files else None
    names = [t.name for g in files for t in g.tensors]
    return type(total) is int and len(names) == total - 1 and PLE not in names


def shard_paths(first: pathlib.Path) -> list[pathlib.Path]:
    """Every shard of the set `first` belongs to (llama.cpp's -0000N-of-0000M names), or `first` alone.  A set whose
    n-gram table is published under a name of its own (ISTA-DASLab's GSQ-RCO builds: one table file for every build,
    to be the build's last shard) is the shards that are there, when they hold every tensor but the table."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    total = int(m.group(2))
    paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total)) for i in range(1, total + 1)]
    have = [p for p in paths if p.is_file()]
    if len(have) < len(paths) and not (first in have and table_alone_missing(have)):
        raise SplitError("missing model shards (wait for the download): "
                         + ", ".join(p.name for p in paths if p not in have))
    return have


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = ARCH + "."
    for k in ("block_count", "ssm.state_size", "ssm.group_count", "ssm.inner_size", "hyper_connection.count",
              "hyper_connection.low_rank"):
        if type(meta.get(p + k)) is not int or meta[p + k] <= 0:
            raise SplitError("%s%s is missing or not a positive integer" % (p, k))
    trunk = trunk_layers(meta)
    state, group, inner = meta[p + "ssm.state_size"], meta[p + "ssm.group_count"], meta[p + "ssm.inner_size"]
    hc, lr = meta[p + "hyper_connection.count"], meta[p + "hyper_connection.low_rank"]
    if inner % state:
        raise SplitError("%sssm.inner_size = %d is not a multiple of ssm.state_size = %d" % (p, inner, state))
    qkv_w, gate_w, beta_w = 2 * state * group + inner, inner, inner // state
    out = {}
    for layer in range(trunk):
        b = "blk.%d." % layer
        out[b + "attn_qkv_gate.weight"] = [(b + "attn_qkv.weight", 0, qkv_w),
                                           (b + "attn_gate.weight", qkv_w, qkv_w + gate_w)]
        out[b + "ssm_beta_alpha.weight"] = [(b + "ssm_beta.weight", 0, beta_w),
                                            (b + "ssm_alpha.weight", beta_w, 2 * beta_w)]
        for half in ("attn", "ffn"):
            out[b + "hc_%s_down_inject.weight" % half] = [(b + "hc_%s_down.weight" % half, 0, lr),
                                                          (b + "hc_%s_inject.weight" % half, lr, lr + hc)]
    return out


def trunk_layers(meta: dict) -> int:
    p = ARCH + "."
    block_count, n_mtp = meta.get(p + "block_count"), meta.get(p + "nextn_predict_layers", 0)
    if type(block_count) is not int or type(n_mtp) is not int or n_mtp < 0 or n_mtp >= block_count:
        raise SplitError("%sblock_count = %r with nextn_predict_layers = %r leaves no trunk" % (p, block_count, n_mtp))
    return block_count - n_mtp


def plan(paths: list[pathlib.Path]) -> dict:
    """What the trunk view holds: its tensors as (name, shape, type id, shard path, absolute offset, bytes), and what
    was left out.  Reads headers only."""
    files = [G.GGUFFile(p) for p in paths]
    meta = files[0].metadata
    arch = meta.get("general.architecture")
    if arch != ARCH:
        raise SplitError("this is %r, not a %s file" % (arch, ARCH))
    trunk = trunk_layers(meta)
    splits = merged_splits(meta)
    mtp = re.compile(r"^blk\.(\d+)\.")
    out, seen, left_mtp, n_split, ple_in = [], set(), 0, 0, None

    def add(name, shape, type_id, path, at, size):
        if name in seen:
            raise SplitError("%s is in the model twice (a merged tensor beside its parts, or in two shards)" % name)
        seen.add(name)
        out.append((name, shape, type_id, path, at, size))

    for path, g in zip(paths, files):
        size_of_file = path.stat().st_size
        order = sorted(g.tensors, key=lambda t: t.offset)
        for i, t in enumerate(order):
            m = mtp.match(t.name)
            if m and int(m.group(1)) >= trunk:
                left_mtp += 1
                continue
            if t.name == PLE:
                ple_in = path
                continue
            at = g.data_start + t.offset
            size = t.expected_bytes()
            if size is None:   # a type this tree has no block size for: its bytes run to the next tensor
                size = (order[i + 1].offset if i + 1 < len(order) else size_of_file - g.data_start) - t.offset
            if size < 0 or at + size > size_of_file:
                raise SplitError("%s: %s runs past the end of the file" % (path.name, t.name))
            if t.name not in splits:
                add(t.name, list(t.shape), t.type_id, path, at, size)
                continue
            parts = splits[t.name]
            geom = G.BLOCK_GEOMETRY.get(t.type_name)
            if len(t.shape) != 2 or geom is None or t.shape[0] % geom[0] or t.expected_bytes() is None:
                raise SplitError("%s is %s %s: its rows are not whole blocks, so it cannot be cut by rows"
                                 % (t.name, t.type_name, t.shape))
            if t.shape[1] != parts[-1][2]:
                names = " + ".join("%d %s" % (r1 - r0, n.split(".")[-2]) for n, r0, r1 in parts)
                raise SplitError("%s has %d rows, the metadata gives %d (%s)"
                                 % (t.name, t.shape[1], parts[-1][2], names))
            row = size // t.shape[1]
            for name, r0, r1 in parts:
                add(name, [t.shape[0], r1 - r0], t.type_id, path, at + r0 * row, (r1 - r0) * row)
            n_split += 1
    return {"meta": meta, "trunk": trunk, "n_mtp": meta.get(ARCH + ".nextn_predict_layers", 0), "tensors": out,
            "left_mtp": left_mtp, "n_split": n_split, "ple_in": ple_in, "alignment": files[0].alignment}


def kv_bytes(src: pathlib.Path, records: list[dict], blocks: int, trunk: int) -> tuple[int, bytes]:
    """The trunk view's metadata: (the number of records, their bytes).  `blocks` is the source's block_count: an
    array of the architecture's with that many entries holds one per block (upstream cuts compress_ratios and
    recurrent_layers by name; this tree's reader, model_spec.hpp, takes any per-layer key as an array of block_count
    entries, attention.head_count_kv among them)."""
    p = ARCH + "."
    out, n = bytearray(), 0
    with open(src, "rb") as f:
        def raw(a: int, b: int) -> bytes:
            f.seek(a)
            return f.read(b - a)

        for rec in records:
            key = rec["key"]
            # one shard: the source's split.count / split.no / split.tensors.count would make the engine and the
            # packer look for shards beside the output
            if key == p + "nextn_predict_layers" or key.startswith("split."):
                continue
            if key == p + "block_count":
                if rec["type"] not in _INT_TYPES:
                    raise SplitError(key + " is not an integer")
                out += raw(rec["start"], rec["end"] - struct.calcsize(_SCALAR[rec["type"]]))
                out += struct.pack("<" + _SCALAR[rec["type"]], trunk)
            elif key.startswith(p) and rec["type"] == T_ARRAY and rec["count"] == blocks and blocks > trunk:
                if rec["elem"] not in _SCALAR:
                    raise SplitError(key + " has one entry per block, but they are not numbers: it cannot be cut")
                out += raw(rec["start"], rec["items"] - 8) + struct.pack("<Q", trunk)
                out += raw(rec["items"], rec["items"] + trunk * struct.calcsize(_SCALAR[rec["elem"]]))
            else:
                out += raw(rec["start"], rec["end"])
            n += 1
    return n, bytes(out)


def write(first: pathlib.Path, out_path: pathlib.Path, quiet: bool = False) -> dict:
    """Write the trunk view of the model whose shard 1 is `first`; returns plan()'s dict."""
    paths = shard_paths(first)
    pl = plan(paths)
    if pl["n_mtp"] == 0 and pl["n_split"] == 0:
        raise SplitError("%s has no in-file MTP block and no merged tensors: it is the engine's layout already"
                         % first.name)
    if out_path.resolve() in [p.resolve() for p in paths]:
        raise SplitError("--out names one of the model's own shards")
    _, records = scan_kv(first)
    n_kv, kv = kv_bytes(first, records, pl["trunk"] + pl["n_mtp"], pl["trunk"])
    align, tensors = pl["alignment"], pl["tensors"]
    infos, offset = bytearray(), 0
    for name, shape, type_id, _, _, size in tensors:
        nb = name.encode("utf-8")
        infos += struct.pack("<Q", len(nb)) + nb
        infos += struct.pack("<I%dQIQ" % len(shape), len(shape), *shape, type_id, offset)
        offset = (offset + size + align - 1) // align * align
    head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(tensors), n_kv) + kv + bytes(infos)
    tmp = out_path.with_name(out_path.name + ".tmp")
    handles: dict = {}
    try:
        with open(tmp, "wb") as fo:
            fo.write(head + b"\0" * (-len(head) % align))
            done, total = 0, sum(t[5] for t in tensors)
            for i, (name, _, _, path, at, size) in enumerate(tensors):
                fi = handles.get(path) or handles.setdefault(path, open(path, "rb"))
                fi.seek(at)
                left = size
                while left:
                    buf = fi.read(min(left, COPY_CHUNK))
                    if not buf:
                        raise SplitError("%s: %s ends early" % (path.name, name))
                    fo.write(buf)
                    left -= len(buf)
                fo.write(b"\0" * (-size % align))
                done += size
                if not quiet and (i + 1) % 256 == 0:
                    print("%d of %d tensors, %.1f of %.1f GiB" % (i + 1, len(tensors), done / 2**30, total / 2**30),
                          flush=True)
        tmp.replace(out_path)
    finally:
        for h in handles.values():
            h.close()
        tmp.unlink(missing_ok=True)
    return pl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True, help="the trunk view to write (a single GGUF)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    # .absolute(), not .resolve(): a Hugging Face snapshot file is a link to a hash-named blob, and the shards are
    # found by the -0000N-of-0000M name
    try:
        pl = write(pathlib.Path(a.gguf).absolute(), pathlib.Path(a.out).absolute(), a.quiet)
    except (SplitError, ValueError, OSError) as e:
        print("qwen4_split_gguf: %s" % e)
        return 1
    print("wrote %s: %d tensors, trunk %d (%d tensors of %d MTP block(s) left out), %d merged tensors split"
          % (a.out, len(pl["tensors"]), pl["trunk"], pl["left_mtp"], pl["n_mtp"], pl["n_split"]))
    if pl["ple_in"] is not None:
        print("%s is left in %s: give that file to the engine as --ple-gguf" % (PLE, pl["ple_in"].name))
    else:
        print("%s (the n-gram table) is in none of the shards read: give the file that holds it to the engine as "
              "--ple-gguf" % PLE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

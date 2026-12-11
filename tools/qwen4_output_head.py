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
tools/qwen4_split_gguf.py; so can the donor.  In place, each tensor keeps this file's type and place:

  the same type in both      the donor's bytes
  a float type in this file  the donor's values (F32, F16, BF16 or Q8_0), rounded to nearest-even into that type

Anything else is refused in place: the two builds must hold `output.weight` in the same type (Q6_K in Enpitsu-JA,
Unsloth's UD-IQ4_XS and GSQ-RCO's Q2_K_XL, IQ3_XXS and IQ3_S; GSQ-RCO's IQ2_S holds Q5_K).  When the donor holds the
head in another type (Enpitsu-JA v2's Q8_0 `output.weight`, or writing into a Q5_K build), pass `--out <new.gguf>`:
the tool writes a new GGUF v3 file with `--gguf`'s metadata and trunk tensors copied byte for byte and the four head
tensors taken from `--donor` in the donor's own types and sizes.  Build the pack (tools/iq_pack.py) after this, or
again: it keeps its own copies of the three small tensors.  --dry-run prints what would be written and changes
nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import qwen4_split_gguf as S  # noqa: E402

HEAD = ("output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")
FLOAT = ("F32", "F16", "BF16")
VOCAB_KEY = "tokenizer.ggml.tokens"
COPY_CHUNK = 64 << 20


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
                            "written, carries over in place (pass --out to rewrite with the donor's types)"
                            % (name, s.type_name, d.type_name, target.path.name))
        if len(data) != d.expected_bytes():
            raise HeadError("%s: %d bytes for a place of %s" % (name, len(data), d.expected_bytes()))
        out.append({"name": name, "offset": target.data_start + d.offset, "data": data, "how": how,
                    "from": s.type_name, "to": d.type_name, "old": read(target, d)})
    return out


def _span(g: G.GGUFFile, order: list[G.TensorInfo], idx: int, file_size: int) -> tuple[int, int]:
    t = order[idx]
    size = t.expected_bytes()
    if size is None:
        end = order[idx + 1].offset if idx + 1 < len(order) else file_size - g.data_start
        size = end - t.offset
    abs_off = g.data_start + t.offset
    if size <= 0 or abs_off + size > file_size:
        raise HeadError("%s ends inside %s" % (g.path.name, t.name))
    return abs_off, size


def _sha256_span(path: pathlib.Path, offset: int, size: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        fh.seek(offset)
        left = size
        while left:
            buf = fh.read(min(left, COPY_CHUNK))
            if not buf:
                raise HeadError("%s ends early while hashing" % path.name)
            h.update(buf)
            left -= len(buf)
    return h.hexdigest()


def plan_rewrite(donor: G.GGUFFile, base: G.GGUFFile) -> tuple[list[dict], list[dict], list[dict]]:
    """Plan a full GGUF v3 rewrite with `base`'s metadata/trunk and `donor`'s four head tensors in donor's types.
    Returns (kv_records, tensor_entries, head_summary)."""
    a, b = donor.metadata.get(VOCAB_KEY), base.metadata.get(VOCAB_KEY)
    if a is not None and b is not None and a != b:
        raise HeadError("the two files' vocabularies differ: the donor's rows are not this file's tokens")
    try:
        _, records = S.scan_kv(base.path)
    except S.SplitError as e:
        raise HeadError(str(e)) from e
    donor_map = {t.name: t for t in donor.tensors}
    base_map = {t.name: t for t in base.tensors}
    for name in HEAD:
        if name not in donor_map:
            raise HeadError("%s holds no %s" % (donor.path.name, name))
        if name not in base_map:
            raise HeadError("%s holds no %s" % (base.path.name, name))
        if list(donor_map[name].shape) != list(base_map[name].shape):
            raise HeadError("%s is %s in the donor and %s in %s"
                            % (name, donor_map[name].shape, base_map[name].shape, base.path.name))
    base_size, donor_size = base.path.stat().st_size, donor.path.stat().st_size
    ob = sorted(base.tensors, key=lambda t: t.offset)
    od = sorted(donor.tensors, key=lambda t: t.offset)
    di = {t.name: i for i, t in enumerate(od)}
    entries: list[dict] = []
    summary_by_name: dict[str, dict] = {}
    for i, t in enumerate(ob):
        if t.name in HEAD:
            d = donor_map[t.name]
            at, size = _span(donor, od, di[t.name], donor_size)
            old_at, old_size = _span(base, ob, i, base_size)
            new_sha = _sha256_span(donor.path, at, size)
            same = (d.type_id == t.type_id and size == old_size
                    and _sha256_span(base.path, old_at, old_size) == new_sha)
            entries.append({"name": t.name, "shape": list(d.shape), "type_id": d.type_id,
                            "src": donor.path, "offset": at, "size": size})
            how = "the donor's bytes" if d.type_name == t.type_name else "%s -> %s (donor's bytes)" % (
                t.type_name, d.type_name)
            summary_by_name[t.name] = {"name": t.name, "from": t.type_name, "to": d.type_name,
                                       "size": size, "how": how, "sha256": new_sha, "same": same}
        else:
            at, size = _span(base, ob, i, base_size)
            entries.append({"name": t.name, "shape": list(t.shape), "type_id": t.type_id,
                            "src": base.path, "offset": at, "size": size})
    return records, entries, [summary_by_name[n] for n in HEAD]


def write_out(donor_path: pathlib.Path, base_path: pathlib.Path, out_path: pathlib.Path,
              dry_run: bool = False) -> list[dict]:
    donor, base = G.GGUFFile(donor_path), G.GGUFFile(base_path)
    records, entries, summary = plan_rewrite(donor, base)
    if dry_run:
        return summary
    kv = b""
    if records:
        with base_path.open("rb") as f:
            f.seek(records[0]["start"])
            kv = f.read(records[-1]["end"] - records[0]["start"])
    align = base.alignment
    infos, offset = bytearray(), 0
    for e in entries:
        nb = e["name"].encode("utf-8")
        infos += struct.pack("<Q", len(nb)) + nb
        infos += struct.pack("<I%dQIQ" % len(e["shape"]), len(e["shape"]), *e["shape"], e["type_id"], offset)
        offset = (offset + e["size"] + align - 1) // align * align
    head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(entries), len(records)) + kv + bytes(infos)
    part = out_path.with_name(out_path.name + ".part")
    handles: dict[pathlib.Path, object] = {}
    try:
        with part.open("wb") as fo:
            fo.write(head + b"\0" * (-len(head) % align))
            for e in entries:
                src: pathlib.Path = e["src"]
                if src not in handles:
                    handles[src] = src.open("rb")
                fi = handles[src]
                fi.seek(e["offset"])  # type: ignore[attr-defined]
                left = e["size"]
                while left:
                    buf = fi.read(min(left, COPY_CHUNK))  # type: ignore[attr-defined]
                    if not buf:
                        raise HeadError("%s ends inside %s" % (src.name, e["name"]))
                    fo.write(buf)
                    left -= len(buf)
                fo.write(b"\0" * (-e["size"] % align))
        os.replace(part, out_path)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    finally:
        for fh in handles.values():
            fh.close()  # type: ignore[attr-defined]
    return summary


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
    ap.add_argument("--gguf", required=True, type=pathlib.Path,
                    help="the GGUF written in place (give a copy), or the base file when --out is given")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="write a new GGUF with the donor's head in its own types and sizes")
    ap.add_argument("--dry-run", action="store_true", help="print what would be written; change nothing")
    a = ap.parse_args(argv)
    if a.donor.resolve() == a.gguf.resolve():
        print("qwen4_output_head: --donor and --gguf are the same file", file=sys.stderr)
        return 2
    if a.out is not None and a.out.resolve() in (a.donor.resolve(), a.gguf.resolve()):
        print("qwen4_output_head: --out must be a different file from --donor and --gguf", file=sys.stderr)
        return 2
    try:
        if a.out is not None:
            summary = write_out(a.donor, a.gguf, a.out, a.dry_run)
        else:
            todo = write(a.donor, a.gguf, a.dry_run)
            summary = [{"name": t["name"], "to": t["to"], "size": len(t["data"]), "how": t["how"],
                        "sha256": hashlib.sha256(t["data"]).hexdigest(), "same": t["data"] == t["old"]}
                       for t in todo]
    except (HeadError, ValueError, OSError) as e:
        print("qwen4_output_head: %s" % e, file=sys.stderr)
        return 1
    for t in summary:
        same = " (already the same bytes)" if t["same"] else ""
        print("%-24s %-5s %12d bytes  %s, sha256 %s%s" % (
            t["name"], t["to"], t["size"], t["how"], t["sha256"][:16], same))
    dest = a.out.name if a.out is not None else a.gguf.name
    print("%s: %s" % (dest, "nothing written (--dry-run)" if a.dry_run else "the output head written"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

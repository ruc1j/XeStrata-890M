#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""qwen4_strata_pack.py: the routed experts of a Qwen4-35B-A3B .strata file (upstream's Compact / Balanced / Ultra
builds, format strata_v1.2) as the experts of an XeStrata pack.

    qwen4_strata_pack.py --strata Qwen4-35B-A3B-Balanced.strata --out PACK

PACK is the pack tools/iq_pack.py made from the build's dense tensors (docs/MODELS).  This tool writes into it:

  experts.v2.bin      every expert, layer by layer in the order of their numbers: a 16-byte head (the gate/up code,
                      the down code, two zero bytes, the down rows' offset, the blob's bytes, a zero word), then the
                      expert as the file has it (fp16 S_xd, the gate rows, the up rows, the down rows), then zero
                      bytes up to the size cpu::native_sk_blob_bytes gives
  native_experts.txt  "# xestrata native experts xs3", a line a layer: layer, the codes of its largest expert, the
                      layer's offset in experts.v2.bin and that expert's bytes
  experts_sk.txt      a line an expert: layer, expert, gate/up code, down code

The file's layout (upstream's engine/src/artifact/strata_layout.hpp and terminal/tools/qwen4_strata_reader.py): a 16 KiB
head with the section table at 0x20 (64-byte entries: offset, length, SHA-256, id, flags, reserved); section 3 is the
expert directory (32-byte entries, layer * n_expert + expert: expert id, gate/up code, down code, class, flags, the
body's offset in section 4, its bytes, the down rows' offset in the body, two reserved words); section 4 holds the
bodies.  A body is fp16 S_xd[n_ff], 2 n_ff rows of n_embd values in the gate/up code, then n_embd rows of n_ff values
in the down code, each row whole super-blocks of 256 values.
"""
import argparse
import os
import struct
import sys

HEAD = 16384
SB_BYTES = {1: 58, 2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}   # a super-block's bytes by code
CODE_NAMES = {1: "S1.5", 2: "S2_K", 3: "S3_K", 4: "S4_K", 5: "S5_K", 6: "S6_K", 7: "S2_E8P", 8: "S8_K"}
MAGIC = b"STRATA\x00"


def blob_bytes(gu: int, dn: int, n_embd: int, n_ff: int):
    """(bytes of the pack's blob, the down rows' offset in it): cpu::native_sk_blob_bytes."""
    at = 16 + n_ff * 2 + 2 * n_ff * (n_embd // 256) * SB_BYTES[gu]
    return (at + n_embd * (n_ff // 256) * SB_BYTES[dn] + 8 + 15) & ~15, at


def sections(f):
    """{id: (offset, length)} of the file's section table."""
    head = f.read(HEAD)
    if len(head) != HEAD or head[:7] != MAGIC:
        raise ValueError("not a .strata file (no STRATA magic)")
    _flags, _profile, nsec = struct.unpack_from("<IHH", head, 8)
    out = {}
    for i in range(nsec):
        off, length, _sha, sid, _fl, _res = struct.unpack_from("<QQ32sIIQ", head, 0x20 + 64 * i)
        out[sid] = (off, length)
    return out


def directory(f, sec, n_layers: int, n_expert: int):
    """The directory's entries as (expert id, gate/up code, down code, body offset, body bytes, down offset)."""
    off, length = sec[3]
    if length < n_layers * n_expert * 32:
        raise ValueError(f"the expert directory has {length // 32} entries, not {n_layers * n_expert}")
    f.seek(off)
    raw = f.read(n_layers * n_expert * 32)
    ents = []
    for i in range(n_layers * n_expert):
        eid, gu, dn, _cls, _fl, body, nbytes, dn_off, _a0, _a1 = struct.unpack_from("<HBBHHQIIII", raw, i * 32)
        if eid != i % n_expert:
            raise ValueError(f"directory entry {i} is expert {eid}, not {i % n_expert}")
        if gu not in SB_BYTES or dn not in SB_BYTES:
            raise ValueError(f"directory entry {i}: unknown super-block code {gu}/{dn}")
        ents.append((eid, gu, dn, body, nbytes, dn_off))
    return ents


def pack(strata: str, out: str, n_layers: int, n_expert: int, n_embd: int, n_ff: int, log=print) -> None:
    with open(strata, "rb") as f:
        sec = sections(f)
        if 3 not in sec or 4 not in sec:
            raise ValueError("the file has no expert directory or no expert bodies (sections 3 and 4)")
        ents = directory(f, sec, n_layers, n_expert)
        body0, body_len = sec[4]
        os.makedirs(out, exist_ok=True)
        layer_lines, kinds, at = [], [], 0
        counts: dict = {}
        tmp = os.path.join(out, "experts.v2.bin.part")
        with open(tmp, "wb") as w:
            for layer in range(n_layers):
                layer_at, largest = at, (0, 0, 0)
                for e in range(n_expert):
                    _eid, gu, dn, body, nbytes, dn_off = ents[layer * n_expert + e]
                    size, my_dn = blob_bytes(gu, dn, n_embd, n_ff)
                    content = my_dn - 16 + n_embd * (n_ff // 256) * SB_BYTES[dn]   # the body's bytes that are read
                    # the body: S_xd and the gate/up rows up to the down rows' offset, then the down rows
                    if dn_off != my_dn - 16:
                        raise ValueError(f"layer {layer} expert {e}: the down rows start at {dn_off} of the body, "
                                         f"{my_dn - 16} by its codes {gu}/{dn}")
                    if content > nbytes or body + content > body_len:
                        raise ValueError(f"layer {layer} expert {e}: a body of {nbytes} bytes holds less than its "
                                         f"codes {gu}/{dn} need ({content})")
                    f.seek(body0 + body)
                    data = f.read(content)
                    if len(data) != content:
                        raise ValueError(f"layer {layer} expert {e}: the file ends inside the body")
                    w.write(struct.pack("<BBHIII", gu, dn, 0, my_dn, size, 0))
                    w.write(data)
                    w.write(b"\0" * (size - 16 - content))
                    kinds.append(f"{layer} {e} {gu} {dn}")
                    counts[(gu, dn)] = counts.get((gu, dn), 0) + 1
                    if size > largest[0]:
                        largest = (size, gu, dn)
                    at += size
                layer_lines.append(f"{layer} {largest[1]} {largest[2]} {layer_at} {largest[0]}")
                if layer % 8 == 7 or layer == n_layers - 1:
                    log(f"  experts.v2.bin: layer {layer + 1} of {n_layers}, {at / 2**30:.2f} GiB")
        os.replace(tmp, os.path.join(out, "experts.v2.bin"))
    with open(os.path.join(out, "native_experts.txt"), "w", encoding="utf-8") as w:
        # (no expert_embd / expert_ff in the header: the loader reads those as the latent MoE's widths)
        w.write(f"# xestrata native experts xs3: layer gu_code d_code offset blob_bytes (n_expert {n_expert}, "
                f"total {at}; .strata v1.2 super-block codes, each expert's own in experts_sk.txt; offsets in "
                f"experts.v2.bin)\n")
        w.write("\n".join(layer_lines) + "\n")
    with open(os.path.join(out, "experts_sk.txt"), "w", encoding="utf-8") as w:
        w.write("# layer expert gu_code d_code (.strata v1.2 super-block codes: 1 S1.5, 2..6 S2_K..S6_K, 7 S2_E8P, "
                "8 S8_K)\n")
        w.write("\n".join(kinds) + "\n")
    for (gu, dn), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        log(f"  {n} experts of {CODE_NAMES[gu]} gate/up and {CODE_NAMES[dn]} down")
    log(f"  experts.v2.bin: {at} bytes; native_experts.txt and experts_sk.txt written to {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strata", required=True, help="the .strata file")
    ap.add_argument("--out", required=True, help="the pack's folder")
    ap.add_argument("--n-layer", type=int, default=40)
    ap.add_argument("--n-expert", type=int, default=256)
    ap.add_argument("--n-embd", type=int, default=2048)
    ap.add_argument("--n-ff", type=int, default=512)
    a = ap.parse_args()
    try:
        pack(a.strata, a.out, a.n_layer, a.n_expert, a.n_embd, a.n_ff)
    except (OSError, ValueError) as e:
        print(f"qwen4_strata_pack: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

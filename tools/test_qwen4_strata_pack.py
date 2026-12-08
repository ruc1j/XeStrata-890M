# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/qwen4_strata_pack.py on a small .strata file made here: the blobs' heads and bytes, the two lists, and the
files it refuses; run python -m unittest discover -s tools -p test_qwen4_strata_pack.py."""
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import qwen4_strata_pack as P  # noqa: E402

LAYERS, EXPERTS, N_EMBD, N_FF = 2, 3, 512, 256
PAIRS = [(4, 5), (6, 8), (3, 4), (1, 1), (7, 7), (6, 6)]   # layer 0's three experts, then layer 1's
ALIGN = 16384


def body_len(gu: int, dn: int) -> int:
    return N_FF * 2 + 2 * N_FF * (N_EMBD // 256) * P.SB_BYTES[gu] + N_EMBD * (N_FF // 256) * P.SB_BYTES[dn]


def make_strata(path: str, *, magic: bytes = P.MAGIC, bad_id: bool = False, bad_dn: bool = False,
                short_body: bool = False) -> list:
    """A .strata file of LAYERS x EXPERTS experts in a scattered order; returns each expert's body bytes."""
    rnd = random.Random(7)
    bodies = [bytes(rnd.getrandbits(8) for _ in range(body_len(gu, dn))) for gu, dn in PAIRS]
    order = list(range(len(PAIRS)))
    rnd.shuffle(order)                       # the file keeps the bodies by how often they are hit, not by number
    sec4 = bytearray()
    where = {}
    for i in order:
        where[i] = len(sec4)
        sec4 += bodies[i]
        sec4 += b"\0" * (-len(sec4) % ALIGN)
    directory = bytearray()
    for i, (gu, dn) in enumerate(PAIRS):
        eid = i % EXPERTS + (1 if bad_id and i == 4 else 0)
        dn_off = N_FF * 2 + 2 * N_FF * (N_EMBD // 256) * P.SB_BYTES[gu] + (2 if bad_dn and i == 1 else 0)
        nbytes = (len(bodies[i]) + ALIGN - 1) // ALIGN * ALIGN
        if short_body and i == 2:
            nbytes = len(bodies[i]) - 4
        directory += struct.pack("<HBBHHQIIII", eid, gu, dn, 0, 1, where[i], nbytes, dn_off, 0, 0)
    sec3_at = P.HEAD
    sec4_at = sec3_at + len(directory) + (-len(directory) % ALIGN)
    head = bytearray(P.HEAD)
    head[:len(magic)] = magic
    struct.pack_into("<IHH", head, 8, 0, 0, 5)
    table = {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (sec3_at, len(directory)), 4: (sec4_at, len(sec4))}
    for sid, (off, length) in table.items():
        struct.pack_into("<QQ32sIIQ", head, 0x20 + 64 * sid, off, length, b"", sid, 0, 0)
    with open(path, "wb") as f:
        f.write(head)
        f.write(directory)
        f.write(b"\0" * (sec4_at - sec3_at - len(directory)))
        f.write(sec4)
    return bodies


class StrataPack(unittest.TestCase):
    def run_pack(self, d: str, **kw):
        src = os.path.join(d, "m.strata")
        bodies = make_strata(src, **kw)
        out = os.path.join(d, "pack")
        P.pack(src, out, LAYERS, EXPERTS, N_EMBD, N_FF, log=lambda *_: None)
        return bodies, out

    def test_blobs_and_lists(self):
        with tempfile.TemporaryDirectory() as d:
            bodies, out = self.run_pack(d)
            data = Path(out, "experts.v2.bin").read_bytes()
            at, layer_at, largest = 0, [], []
            for layer in range(LAYERS):
                layer_at.append(at)
                sizes = []
                for e in range(EXPERTS):
                    i = layer * EXPERTS + e
                    gu, dn = PAIRS[i]
                    size, dn_off = P.blob_bytes(gu, dn, N_EMBD, N_FF)
                    self.assertEqual(size % 16, 0)
                    self.assertGreaterEqual(size - 16 - len(bodies[i]), 8)        # the bytes after the last row
                    head = struct.unpack_from("<BBHIII", data, at)
                    self.assertEqual(head, (gu, dn, 0, dn_off, size, 0))
                    self.assertEqual(data[at + 16:at + 16 + len(bodies[i])], bodies[i])
                    self.assertEqual(data[at + 16 + len(bodies[i]):at + size], b"\0" * (size - 16 - len(bodies[i])))
                    self.assertEqual(dn_off, 16 + N_FF * 2 + 2 * N_FF * (N_EMBD // 256) * P.SB_BYTES[gu])
                    sizes.append((size, gu, dn))
                    at += size
                largest.append(max(sizes))
            self.assertEqual(at, len(data))
            lines = Path(out, "native_experts.txt").read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("# xestrata native experts xs3"))
            self.assertIn(f"(n_expert {EXPERTS},", lines[0])
            self.assertNotIn("expert_embd", lines[0])                              # the latent MoE's key
            self.assertEqual(lines[1:], [f"{layer} {largest[layer][1]} {largest[layer][2]} {layer_at[layer]} "
                                         f"{largest[layer][0]}" for layer in range(LAYERS)])
            kinds = [x for x in Path(out, "experts_sk.txt").read_text(encoding="utf-8").splitlines() if x[0] != "#"]
            self.assertEqual(kinds, [f"{i // EXPERTS} {i % EXPERTS} {gu} {dn}" for i, (gu, dn) in enumerate(PAIRS)])
            self.assertFalse(Path(out, "experts.v2.bin.part").exists())

    def test_refuses_another_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "not a .strata file"):
                self.run_pack(d, magic=b"GGUF\x03\x00\x00")

    def test_refuses_a_directory_out_of_order(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "directory entry 4 is expert 2, not 1"):
                self.run_pack(d, bad_id=True)

    def test_refuses_down_rows_elsewhere(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "layer 0 expert 1: the down rows start at"):
                self.run_pack(d, bad_dn=True)

    def test_refuses_a_short_body(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "layer 0 expert 2: a body of"):
                self.run_pack(d, short_body=True)


if __name__ == "__main__":
    unittest.main()

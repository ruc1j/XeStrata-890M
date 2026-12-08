# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/decode_bytes.py on a small model made here: the bytes by role, the routed experts' share, the MTP block and
the tables left out, the trunk view's count; run python -m unittest discover -s tools -p test_decode_bytes.py."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import decode_bytes as D  # noqa: E402
import qwen4_split_gguf as S  # noqa: E402
import test_qwen4_split_gguf as F  # noqa: E402

EXPERT_KVS = (("qwen4exp.expert_count", "u32", F.EXPERTS), ("qwen4exp.expert_used_count", "u32", 1))


def size(type_name: str, shape: list) -> int:
    return len(F.tensor_bytes(type_name, shape))


class DecodeBytes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def model(self, name="m.gguf", extra=EXPERT_KVS, tensors=None) -> Path:
        p = self.dir / name
        F.write_gguf(p, F.model_kvs(extra=extra), F.model_tensors() if tensors is None else tensors)
        return p

    def expected(self) -> dict:
        """The fixture's four trunk layers (0-2 recurrent, 3 full attention), a role at a time."""
        n, lr, hc, ff, ne = F.N, F.LR, F.HC, F.FF, F.EXPERTS
        gdn = size("Q4_K", [n, F.QKV + F.INNER]) + size("BF16", [n, 2 * F.BETA]) + size("Q8_0", [n, F.INNER])
        return {
            "routed experts": 4 * (2 * size("Q4_K", [n, ff, ne]) + size("Q8_0", [ff, n, ne])) / ne,
            "shared expert": 0,
            "attention": 4 * size("F32", [n]) + 3 * gdn + size("IQ4_XS", [n, 64]),
            "hyper-connection": 4 * (size("Q8_0", [hc * n, lr + hc]) + size("F32", [hc * n, lr + hc])
                                     + size("BF16", [lr, hc * n])),
            "output head": 0,
            "other": 4 * size("F32", [n, ne]),
        }

    def test_bytes_by_role(self):
        c = D.count(self.model())
        self.assertEqual(c["bytes"], self.expected())
        self.assertEqual((c["experts"], c["trunk"]), ((1, F.EXPERTS), F.TRUNK))
        self.assertEqual(c["mtp"], len(F.layer_tensors(F.TRUNK, True)))          # blk.4, the in-file MTP block
        self.assertEqual(set(c["types"]["hyper-connection"]), {"Q8_0", "F32", "BF16"})
        self.assertEqual(sum(c["types"]["attention"].values()), c["bytes"]["attention"])

    def test_the_head_and_the_tables(self):
        tensors = F.model_tensors() + [
            ("output.weight", [F.N, 96], "Q4_K", F.tensor_bytes("Q4_K", [F.N, 96])),
            ("output_hc_up.weight", [F.LR, F.N], "BF16", F.tensor_bytes("BF16", [F.LR, F.N])),
            ("blk.0.ffn_down_shexp.weight", [F.FF, F.N], "Q8_0", F.tensor_bytes("Q8_0", [F.FF, F.N])),
            ("per_layer_token_embd.weight", [F.N // 8, 64], "IQ4_NL", F.tensor_bytes("IQ4_NL", [F.N // 8, 64]))]
        want = self.expected()
        want["output head"] = size("Q4_K", [F.N, 96])
        want["hyper-connection"] += size("BF16", [F.LR, F.N])
        want["shared expert"] = size("Q8_0", [F.FF, F.N])
        self.assertEqual(D.count(self.model(tensors=tensors))["bytes"], want)   # neither table is in it

    def test_the_trunk_view_counts_the_same(self):
        first = self.model("m-00001-of-00002.gguf",
                           extra=EXPERT_KVS + (("split.no", "u16", 0), ("split.count", "u16", 2),
                                               ("split.tensors.count", "i32", len(F.model_tensors()) + 1)))
        out = self.dir / "trunk.gguf"
        S.write(first, out, quiet=True)                   # the n-gram table published apart: shard 1 alone
        a, b = D.count(first), D.count(out)
        self.assertEqual(a["bytes"], b["bytes"])
        self.assertEqual((b["mtp"], b["trunk"]), (0, F.TRUNK))

    def test_report_and_rates(self):
        c = D.count(self.model())
        total = sum(c["bytes"].values())
        text = D.report(c, 50.0, 2.0)
        self.assertIn("a decode step     %8.1f MB" % (total / 1e6), text)
        self.assertIn("1 of %d routed experts a layer" % F.EXPERTS, text)
        self.assertIn("at 50.0 tok/s a step takes 20.0 ms: the bytes were read at %.1f GB/s" % (total / 1e9 * 50), text)
        self.assertIn("at 2.0 GB/s the bytes take %.1f ms: %.1f tok/s at most" % (total / 2e6, 2e9 / total), text)
        self.assertNotIn("shared expert", text)                                  # a role with no bytes has no line
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(D.main(["--gguf", str(self.dir / "m.gguf")]), 0)
        self.assertNotIn("tok/s", said.getvalue())

    def test_refuses_what_it_cannot_count(self):
        with self.assertRaisesRegex(ValueError, "expert_used_count = 0 of expert_count = 0"):
            D.count(self.model(extra=()))
        bad = self.dir / "bad.gguf"
        F.write_gguf(bad, [("general.name", "string", "x")], [])
        with self.assertRaisesRegex(ValueError, "no general.architecture"):
            D.count(bad)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(D.main(["--gguf", str(self.dir / "none-00001-of-00002.gguf")]), 1)
        self.assertIn("missing model shards", said.getvalue())


if __name__ == "__main__":
    unittest.main()

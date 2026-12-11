# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/qwen4_output_head.py on two small files made here: the four tensors carried over, each in the written file's
type, the rest of the file left as it was, and what is refused; run
python -m unittest discover -s tools -p test_qwen4_output_head.py."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import gguf_reader as G  # noqa: E402
import qwen4_output_head as H  # noqa: E402
import test_qwen4_split_gguf as F  # noqa: E402

N, VOCAB, LR = 256, 8, 32
KVS = [("general.architecture", "string", "qwen4exp")]


def q8_0(x: np.ndarray) -> bytes:
    """Q8_0 blocks whose values are exactly scale * int8."""
    out = bytearray()
    for block in np.asarray(x, np.float32).reshape(-1, 32):
        scale = np.float16(max(float(np.abs(block).max()), 1e-3) / 127)
        q = np.clip(np.round(block / np.float32(scale)), -127, 127).astype(np.int8)
        out += scale.tobytes() + q.tobytes()
    return bytes(out)


def tensors(head: dict, extra_first: bool = False) -> list:
    """A file's tensors: the head (name -> (shape, type, bytes)) and two others around it."""
    other = [("blk.0.attn_norm.weight", [N], "F32", os.urandom(4 * N)),
             ("token_embd.weight", [N, VOCAB], "Q8_0", F.tensor_bytes("Q8_0", [N, VOCAB]))]
    mine = [(name, shape, type_name, data) for name, (shape, type_name, data) in head.items()]
    return other[:1] + mine + other[1:] if not extra_first else other + mine


class OutputHead(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(7)
        self.down = rng.standard_normal(4 * N * LR).astype(np.float32) * 0.05
        self.up = rng.standard_normal(LR * 4 * N).astype(np.float32) * 0.1
        self.norm = rng.standard_normal(4 * N).astype(np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def donor(self, weight_type="Q6_K", kvs=KVS) -> Path:
        """The donor as a derivative's file: the small projections in Q8_0."""
        p = self.dir / "donor.gguf"
        F.write_gguf(p, kvs, tensors({
            "output.weight": ([N, VOCAB], weight_type, F.tensor_bytes(weight_type, [N, VOCAB])),
            "output_hc_norm.weight": ([4 * N], "F32", self.norm.tobytes()),
            "output_hc_down.weight": ([4 * N, LR], "Q8_0", q8_0(self.down)),
            "output_hc_up.weight": ([LR, 4 * N], "Q8_0", q8_0(self.up)),
        }, extra_first=True))
        return p

    def target(self, hc_type="BF16", kvs=KVS, vocab=VOCAB) -> Path:
        p = self.dir / "target.gguf"
        F.write_gguf(p, kvs, tensors({
            "output.weight": ([N, vocab], "Q6_K", F.tensor_bytes("Q6_K", [N, vocab])),
            "output_hc_norm.weight": ([4 * N], "F32", os.urandom(16 * N)),
            "output_hc_down.weight": ([4 * N, LR], hc_type, F.tensor_bytes(hc_type, [4 * N, LR])),
            "output_hc_up.weight": ([LR, 4 * N], hc_type, F.tensor_bytes(hc_type, [LR, 4 * N])),
        }))
        return p

    @staticmethod
    def raw(path: Path, name: str) -> bytes:
        g = G.GGUFFile(path)
        return H.read(g, H.find(g, name))

    def run_tool(self, *argv) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = H.main([str(a) for a in argv])
        return rc, out.getvalue(), err.getvalue()

    def test_the_head_carries_over_and_nothing_else_changes(self):
        donor, target = self.donor(), self.target()
        before = target.read_bytes()
        layout = [(t.name, t.type_name, t.offset) for t in G.GGUFFile(target).tensors]
        others = {n: self.raw(target, n) for n in ("blk.0.attn_norm.weight", "token_embd.weight")}
        rc, out, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("the output head written", out)
        self.assertEqual(len(target.read_bytes()), len(before))
        self.assertEqual([(t.name, t.type_name, t.offset) for t in G.GGUFFile(target).tensors], layout)
        # the same type: the donor's bytes
        self.assertEqual(self.raw(target, "output.weight"), self.raw(donor, "output.weight"))
        self.assertEqual(self.raw(target, "output_hc_norm.weight"), self.norm.tobytes())
        # Q8_0 into BF16: the donor's values, each within BF16's half step of 2^-8
        for name in ("output_hc_down.weight", "output_hc_up.weight"):
            want = H.values("Q8_0", self.raw(donor, name))
            got = H.values("BF16", self.raw(target, name))
            self.assertEqual(got.shape, want.shape)
            self.assertTrue(np.all(np.abs(got - want) <= np.abs(want) * 2.0 ** -8), name)
        for name, data in others.items():
            self.assertEqual(self.raw(target, name), data, name)

    def test_bf16_rounds_to_nearest_even(self):
        x = np.array([1.0, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, -(1.0 + 2.0 ** -7), 0.0], np.float32)
        got = H.values("BF16", H.stored("BF16", x))
        # a tie goes to the even mantissa: 1 + 2^-8 down to 1, 1 + 3 * 2^-8 up to 1 + 2^-6
        np.testing.assert_array_equal(got, np.array([1.0, 1.0, 1.0 + 2.0 ** -6, -(1.0 + 2.0 ** -7), 0.0], np.float32))
        np.testing.assert_array_equal(H.values("F16", H.stored("F16", x[:1])), x[:1])

    def test_a_dry_run_writes_nothing(self):
        donor, target = self.donor(), self.target()
        before = target.read_bytes()
        rc, out, _ = self.run_tool("--donor", donor, "--gguf", target, "--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("nothing written", out)
        self.assertEqual(target.read_bytes(), before)

    def test_a_second_run_finds_the_same_bytes(self):
        donor, target = self.donor(), self.target()
        self.run_tool("--donor", donor, "--gguf", target)
        once = target.read_bytes()
        rc, out, _ = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("already the same bytes"), 4)
        self.assertEqual(target.read_bytes(), once)

    def test_another_type_of_output_weight_is_refused(self):
        donor, target = self.donor(weight_type="Q8_0"), self.target()
        before = target.read_bytes()
        rc, _, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 1)
        self.assertIn("output.weight is Q8_0 in the donor and Q6_K", err)
        self.assertEqual(target.read_bytes(), before)

    def test_a_float_donor_into_a_quantized_place_is_refused(self):
        donor = self.dir / "donor.gguf"
        F.write_gguf(donor, KVS, tensors({
            "output.weight": ([N, VOCAB], "Q6_K", F.tensor_bytes("Q6_K", [N, VOCAB])),
            "output_hc_norm.weight": ([4 * N], "F32", self.norm.tobytes()),
            "output_hc_down.weight": ([4 * N, LR], "BF16", H.stored("BF16", self.down)),
            "output_hc_up.weight": ([LR, 4 * N], "BF16", H.stored("BF16", self.up)),
        }))
        target = self.target(hc_type="Q8_0")
        before = target.read_bytes()
        rc, _, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 1)
        self.assertIn("output_hc_down.weight is BF16 in the donor and Q8_0", err)
        self.assertEqual(target.read_bytes(), before)

    def test_other_shapes_and_other_vocabularies_are_refused(self):
        donor, target = self.donor(), self.target(vocab=2 * VOCAB)
        rc, _, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 1)
        self.assertIn("output.weight is [256, 8] in the donor", err)
        a = KVS + [("tokenizer.ggml.tokens", "array:string", ["a", "b"])]
        b = KVS + [("tokenizer.ggml.tokens", "array:string", ["a", "c"])]
        donor, target = self.donor(kvs=a), self.target(kvs=b)
        rc, _, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 1)
        self.assertIn("vocabularies differ", err)

    def test_a_file_without_the_head_and_the_same_file_twice_are_refused(self):
        donor, target = self.dir / "donor.gguf", self.target()
        F.write_gguf(donor, KVS, tensors({}))
        rc, _, err = self.run_tool("--donor", donor, "--gguf", target)
        self.assertEqual(rc, 1)
        self.assertIn("donor.gguf holds no output.weight", err)
        rc, _, err = self.run_tool("--donor", target, "--gguf", target)
        self.assertEqual(rc, 2)
        self.assertIn("the same file", err)

    def test_out_rewrites_with_different_head_types(self):
        kvs = KVS + [("tokenizer.ggml.tokens", "array:string", ["a", "b"])]
        donor = self.donor(weight_type="Q8_0", kvs=kvs)
        target = self.target(hc_type="BF16", kvs=kvs)
        out_path = self.dir / "reheaded.gguf"
        before_target = target.read_bytes()
        others = {n: self.raw(target, n) for n in ("blk.0.attn_norm.weight", "token_embd.weight")}
        rc, out, err = self.run_tool("--donor", donor, "--gguf", target, "--out", out_path)
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("Q6_K -> Q8_0", out)
        self.assertIn("reheaded.gguf: the output head written", out)
        self.assertEqual(target.read_bytes(), before_target)   # base file is left untouched
        g_out = G.GGUFFile(out_path)
        self.assertEqual(g_out.metadata, G.GGUFFile(target).metadata)
        self.assertEqual([t.name for t in g_out.tensors], [t.name for t in G.GGUFFile(target).tensors])
        for name in H.HEAD:
            want_t = H.find(G.GGUFFile(donor), name)
            got_t = H.find(g_out, name)
            self.assertEqual(got_t.type_name, want_t.type_name, name)
            self.assertEqual(self.raw(out_path, name), self.raw(donor, name), name)
        for name, data in others.items():
            self.assertEqual(self.raw(out_path, name), data, name)

    def test_out_dry_run_and_error_checks(self):
        donor = self.donor(weight_type="Q8_0")
        target = self.target()
        out_path = self.dir / "dry.gguf"
        rc, out, err = self.run_tool("--donor", donor, "--gguf", target, "--out", out_path, "--dry-run")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("nothing written (--dry-run)", out)
        self.assertFalse(out_path.exists())
        # refusing --out equal to --gguf or --donor
        for same in (target, donor):
            rc, _, err = self.run_tool("--donor", donor, "--gguf", target, "--out", same)
            self.assertEqual(rc, 2)
            self.assertIn("different file", err)
        # refusing shape mismatch on --out
        bad_target = self.target(vocab=2 * VOCAB)
        rc, _, err = self.run_tool("--donor", donor, "--gguf", bad_target, "--out", out_path)
        self.assertEqual(rc, 1)
        self.assertIn("output.weight is [256, 8] in the donor", err)
        self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()

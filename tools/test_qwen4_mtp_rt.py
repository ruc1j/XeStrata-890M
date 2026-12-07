# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/qwen4_mtp_rt.py: the in-file MTP block becomes the draft layer's runtime files, every tensor where
src/core/mtp.cpp reads it; run python -m unittest discover -s tools -p test_qwen4_mtp_rt.py."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

from _paths import add_gguf_py  # noqa: E402

try:
    add_gguf_py()                       # llama.cpp's gguf-py: setup.py clones it; gguf_py() exits when absent
    from gguf import GGUFWriter, GGMLQuantizationType as Q, quants  # noqa: E402
    import mtp_pack  # noqa: E402
    import qwen4_mtp_rt as M  # noqa: E402
except SystemExit:
    GGUF_PY = None
else:
    GGUF_PY = "found"

# a small model: one trunk layer and the MTP block blk.1
N, HC, LR, FF, NE, NH, NKV, HD = 128, 2, 8, 64, 2, 2, 1, 32
BLOB = 3 * (N * FF * 18 // 64)


def bf16_exact(x):
    """float32 values that BF16 holds exactly."""
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)


def mtp_block(rng):
    """The MTP block's tensors as numpy arrays in GGUF's reversed order ([ne1, ne0]), and their types."""
    def r(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)
    t = {"nextn.eh_proj.weight": (r(N, 2 * N), Q.Q8_0),
         "nextn.enorm.weight": (1 + r(N), Q.F32), "nextn.hnorm.weight": (1 + r(HC * N), Q.F32),
         "nextn.hc_head_norm.weight": (1 + r(HC * N), Q.F32),
         "nextn.hc_head_down.weight": (bf16_exact(r(LR, HC * N)), Q.F32),
         "nextn.hc_head_up.weight": (bf16_exact(r(HC * N, LR)), Q.F32),
         "attn_q.weight": (r(2 * NH * HD, N), Q.Q8_0), "attn_k.weight": (r(NKV * HD, N), Q.Q8_0),
         "attn_v.weight": (r(NKV * HD, N), Q.Q8_0), "attn_output.weight": (r(N, NH * HD), Q.Q8_0),
         "attn_q_norm.weight": (1 + r(HD), Q.F32), "attn_k_norm.weight": (1 + r(HD), Q.F32),
         "indexer.q_proj.weight": (r(64, N), Q.F32),
         "ffn_gate_inp.weight": (bf16_exact(r(NE, N)), Q.F32), "ffn_gate_inp_shexp.weight": (bf16_exact(r(N)), Q.F32),
         "ffn_gate_shexp.weight": (r(FF, N), Q.Q8_0), "ffn_up_shexp.weight": (r(FF, N), Q.Q8_0),
         "ffn_down_shexp.weight": (r(N, FF), Q.Q8_0),
         "ffn_gate_exps.weight": (r(NE, FF, N), Q.F32), "ffn_up_exps.weight": (r(NE, FF, N), Q.F32),
         "ffn_down_exps.weight": (r(NE, N, FF), Q.F32)}
    for half in ("attn", "ffn"):
        t["hc_%s_norm.weight" % half] = (1 + r(HC * N), Q.F32)
        t["hc_%s_down_inject.weight" % half] = (bf16_exact(r(LR + HC, HC * N)), Q.F32)
        t["hc_%s_up.weight" % half] = (bf16_exact(r(HC * N, LR)), Q.F32)
    return t


def write_model(path, block, n_mtp=1):
    w = GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.embedding_length", N)
    if n_mtp:
        w.add_uint32("qwen4exp.nextn_predict_layers", n_mtp)
    w.add_tensor("blk.0.attn_norm.weight", np.ones(N, dtype=np.float32))
    for name, (values, kind) in block.items():
        w.add_tensor("blk.1." + name, quants.quantize(values, kind), raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read_rt(out):
    raw = (out / "dense.bin").read_bytes()
    dense = {}
    for line in (out / "dense.txt").read_text().splitlines():
        name, kind, rows, cols, off, size = line.split()
        dense[name] = (kind, int(rows), int(cols), raw[int(off):int(off) + int(size)])
    return dense


def q8_values(entry):
    kind, rows, cols, raw = entry
    assert kind == "q8_0"
    return mtp_pack.dequant("q8_0", np.frombuffer(raw, dtype=np.uint8), rows * cols).reshape(rows, cols)


def bf16_values(entry):
    kind, rows, cols, raw = entry
    assert kind == "bf16"
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)


def expert_weights(blob):
    """One Q2_0 blob back to (gate [FF, N], up [FF, N], down [N, FF]) (include/strata/kernels/cpu/expert.hpp)."""
    b = np.frombuffer(blob, dtype=np.uint8)
    gu_codes, d_codes, gu_scales = 2 * FF * (N // 64) * 16, N * (FF // 64) * 16, 2 * FF * (N // 64) * 2

    def rows(codes, scales, n_rows, n_cols):
        blocks = np.concatenate([scales.reshape(n_rows, n_cols // 64, 2), codes.reshape(n_rows, n_cols // 64, 16)], 2)
        return mtp_pack.dequant("q2_0", blocks.reshape(-1), n_rows * n_cols).reshape(n_rows, n_cols)
    inter = rows(b[:gu_codes], b[gu_codes + d_codes:gu_codes + d_codes + gu_scales], 2 * FF, N)
    down = rows(b[gu_codes:gu_codes + d_codes], b[gu_codes + d_codes + gu_scales:], N, FF)
    return inter[0::2], inter[1::2], down


def corr(a, b):
    return float(np.corrcoef(a.reshape(-1), b.reshape(-1))[0, 1])


class Qwen4MtpRtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if GGUF_PY is None:
            raise unittest.SkipTest("llama.cpp's gguf-py not found: run setup.py (it clones llama.cpp into "
                                    "third_party/) or set XESTRATA_GGUF_PY")
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.block = mtp_block(np.random.default_rng(7))
        write_model(root / "model.gguf", cls.block)
        (root / "vocab.bin").write_bytes(np.arange(5, dtype=np.int32).tobytes())
        cls.out = root / "rt"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = M.main(["--gguf", str(root / "model.gguf"), "--out", str(cls.out),
                         "--draft-vocab", str(root / "vocab.bin")])
        assert rc == 0, rc
        cls.dense = read_rt(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def src(self, name):
        return self.block[name][0]

    def test_names_and_shapes_are_the_checkpoints(self):
        want = {"fc_embedding.weight": ("q8_0", N, N), "fc_hidden.weight": ("q8_0", N, N),
                "pre_fc_norm_embedding.weight": ("f32", 1, N), "pre_fc_norm_hidden.weight": ("f32", 1, HC * N),
                "hyper_connection_mixer.hc_norm.weight": ("f32", 1, HC * N),
                "hyper_connection_mixer.input_mix_weight_down.weight": ("bf16", LR, HC * N),
                "hyper_connection_mixer.input_mix_weight_up.weight": ("bf16", HC * N, LR),
                "self_attn.q_proj.weight": ("q8_0", 2 * NH * HD, N), "self_attn.k_proj.weight": ("q8_0", NKV * HD, N),
                "self_attn.v_proj.weight": ("q8_0", NKV * HD, N), "self_attn.o_proj.weight": ("q8_0", N, NH * HD),
                "self_attn.q_norm.weight": ("f32", 1, HD), "self_attn.k_norm.weight": ("f32", 1, HD),
                "mlp.gate.weight": ("bf16", NE, N), "mlp.shared_expert_gate.weight": ("bf16", 1, N),
                "mlp.shared_expert.gate_proj.weight": ("q8_0", FF, N),
                "mlp.shared_expert.up_proj.weight": ("q8_0", FF, N),
                "mlp.shared_expert.down_proj.weight": ("q8_0", N, FF)}
        for rt in ("attn_hyper_connection", "mlp_hyper_connection"):
            want.update({rt + ".hc_norm.weight": ("f32", 1, HC * N),
                         rt + ".input_mix_weight_down.weight": ("bf16", LR, HC * N),
                         rt + ".input_mix_weight_up.weight": ("bf16", HC * N, LR),
                         rt + ".block_inject_weight.weight": ("bf16", HC, HC * N)})
        self.assertEqual({k: v[:3] for k, v in self.dense.items()}, want)   # and no indexer
        for kind, _, _, raw in self.dense.values():
            self.assertTrue(kind in ("q8_0", "bf16", "f32"))
            self.assertGreater(len(raw), 0)

    def test_eh_proj_is_cut_by_input_column_embedding_first(self):
        eh = self.src("nextn.eh_proj.weight")
        emb, hid = q8_values(self.dense["fc_embedding.weight"]), q8_values(self.dense["fc_hidden.weight"])
        self.assertLess(np.abs(emb - eh[:, :N]).max(), 2e-3)
        self.assertLess(np.abs(hid - eh[:, N:]).max(), 2e-3)

    def test_down_inject_is_down_rows_then_inject_rows(self):
        for rt, src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            di = self.src(src + "_down_inject.weight")
            np.testing.assert_array_equal(bf16_values(self.dense[rt + ".input_mix_weight_down.weight"]), di[:LR])
            np.testing.assert_array_equal(bf16_values(self.dense[rt + ".block_inject_weight.weight"]), di[LR:])
            np.testing.assert_array_equal(bf16_values(self.dense[rt + ".input_mix_weight_up.weight"]),
                                          self.src(src + "_up.weight"))

    def test_norms_are_copied_as_the_file_has_them(self):
        for rt, src in (("pre_fc_norm_embedding.weight", "nextn.enorm.weight"),
                        ("pre_fc_norm_hidden.weight", "nextn.hnorm.weight"),
                        ("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight"),
                        ("self_attn.q_norm.weight", "attn_q_norm.weight")):
            raw = self.dense[rt][3]
            np.testing.assert_array_equal(np.frombuffer(raw, dtype=np.float32), self.src(src))   # no "+1"

    def test_routers_are_bf16(self):
        np.testing.assert_array_equal(bf16_values(self.dense["mlp.gate.weight"]), self.src("ffn_gate_inp.weight"))
        np.testing.assert_array_equal(bf16_values(self.dense["mlp.shared_expert_gate.weight"])[0],
                                      self.src("ffn_gate_inp_shexp.weight"))

    def test_experts_are_q2_0_blobs_with_gate_and_up_interleaved(self):
        data = (self.out / "experts.bin").read_bytes()
        self.assertEqual(len(data), NE * BLOB)
        for e in range(NE):
            gate, up, down = expert_weights(data[e * BLOB:(e + 1) * BLOB])
            self.assertGreater(corr(gate, self.src("ffn_gate_exps.weight")[e]), 0.85)
            self.assertGreater(corr(up, self.src("ffn_up_exps.weight")[e]), 0.85)
            self.assertGreater(corr(down, self.src("ffn_down_exps.weight")[e]), 0.85)
            self.assertLess(abs(corr(gate, self.src("ffn_up_exps.weight")[e])), 0.2)

    def test_draft_vocab_is_copied(self):
        self.assertEqual((self.out / "draft_vocab.bin").read_bytes(), np.arange(5, dtype=np.int32).tobytes())

    def test_a_file_without_an_mtp_block_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_model(Path(d) / "trunk.gguf", self.block, n_mtp=0)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = M.main(["--gguf", str(Path(d) / "trunk.gguf"), "--out", str(Path(d) / "rt")])
            self.assertEqual(rc, 1)
            self.assertIn("nextn_predict_layers", err.getvalue())
            self.assertFalse((Path(d) / "rt").exists())


if __name__ == "__main__":
    unittest.main()

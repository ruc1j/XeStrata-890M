# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/qwen4_mtp_rt.py: the in-file MTP block becomes the draft layer's runtime files, every tensor where
src/core/mtp.cpp reads it; run python -m unittest discover -s tools -p test_qwen4_mtp_rt.py."""
import contextlib
import io
import json
from pathlib import Path
import struct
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


def checkpoint_of(block):
    """The block's values under a checkpoint's names (a Hugging Face Qwen4 checkpoint's mtp.* tensors): what
    llama.cpp's converter fuses is apart, and a norm is its weight less the 1 the converter adds."""
    def v(name):
        return block[name][0]
    m, lay = "mtp.", "mtp.layers.0."
    eh, gate, up = v("nextn.eh_proj.weight"), v("ffn_gate_exps.weight"), v("ffn_up_exps.weight")
    c = {m + "fc_embedding.weight": eh[:, :N], m + "fc_hidden.weight": eh[:, N:],
         m + "pre_fc_norm_embedding.weight": v("nextn.enorm.weight") - 1,
         m + "pre_fc_norm_hidden.weight": v("nextn.hnorm.weight") - 1,
         m + "hyper_connection_mixer.hc_norm.weight": v("nextn.hc_head_norm.weight") - 1,
         m + "hyper_connection_mixer.input_mix_weight_down.weight": v("nextn.hc_head_down.weight"),
         m + "hyper_connection_mixer.input_mix_weight_up.weight": v("nextn.hc_head_up.weight"),
         lay + "self_attn.q_proj.weight": v("attn_q.weight"), lay + "self_attn.k_proj.weight": v("attn_k.weight"),
         lay + "self_attn.v_proj.weight": v("attn_v.weight"), lay + "self_attn.o_proj.weight": v("attn_output.weight"),
         lay + "self_attn.q_norm.weight": v("attn_q_norm.weight") - 1,
         lay + "self_attn.k_norm.weight": v("attn_k_norm.weight") - 1,
         lay + "self_attn.indexer.index_qk_proj.weight": v("indexer.q_proj.weight"),          # not read
         lay + "mlp.gate.weight": v("ffn_gate_inp.weight"),
         lay + "mlp.shared_expert_gate.weight": v("ffn_gate_inp_shexp.weight").reshape(1, N),
         lay + "mlp.experts.gate_up_proj": np.concatenate([gate, up], axis=1),
         lay + "mlp.experts.down_proj": v("ffn_down_exps.weight")}
    for part in ("gate", "up", "down"):
        c[lay + "mlp.shared_expert.%s_proj.weight" % part] = v("ffn_%s_shexp.weight" % part)
    for src, half in (("attn_hyper_connection", "attn"), ("mlp_hyper_connection", "ffn")):
        di = v("hc_%s_down_inject.weight" % half)
        c[lay + src + ".input_mix_weight_down.weight"], c[lay + src + ".block_inject_weight.weight"] = di[:LR], di[LR:]
        c[lay + src + ".hc_norm.weight"] = v("hc_%s_norm.weight" % half) - 1
        c[lay + src + ".input_mix_weight_up.weight"] = v("hc_%s_up.weight" % half)
    return c


def write_safetensors(path, tensors, bf16=()):
    """A safetensors file: an 8-byte header length, the JSON header, the data.  `bf16`: the names stored as BF16."""
    head, data = {"__metadata__": {"format": "pt"}}, bytearray()
    for name, x in tensors.items():
        x = np.ascontiguousarray(x, dtype=np.float32)
        raw = (x.view(np.uint32) >> 16).astype(np.uint16).tobytes() if name in bf16 else x.tobytes()
        head[name] = {"dtype": "BF16" if name in bf16 else "F32", "shape": list(x.shape),
                      "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(data))


class Qwen4MtpRtCheckpointTests(unittest.TestCase):
    """--safetensors: a checkpoint's mtp.* tensors give the files the same block gives from a GGUF."""

    @classmethod
    def setUpClass(cls):
        if GGUF_PY is None:
            raise unittest.SkipTest("llama.cpp's gguf-py not found")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        # a block whose every value both files hold exactly: BF16-exact values, stored as F32 in the GGUF
        block = {k: (bf16_exact(v), Q.F32) for k, (v, _) in mtp_block(np.random.default_rng(11)).items()}
        cls.ckpt = checkpoint_of(block)
        for k in list(cls.ckpt):                     # a norm's weight less 1 and the 1 added back, as the tool will
            if cls.ckpt[k].ndim == 1:
                cls.ckpt[k] = bf16_exact(cls.ckpt[k])
        norms = {"nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
                 "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
                 "nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
                 "attn_q_norm.weight": "mtp.layers.0.self_attn.q_norm.weight",
                 "attn_k_norm.weight": "mtp.layers.0.self_attn.k_norm.weight",
                 "hc_attn_norm.weight": "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                 "hc_ffn_norm.weight": "mtp.layers.0.mlp_hyper_connection.hc_norm.weight"}
        for g, c in norms.items():
            block[g] = (cls.ckpt[c] + np.float32(1.0), Q.F32)
        write_model(cls.root / "model.gguf", block)
        write_safetensors(cls.root / "head.safetensors", cls.ckpt,
                          bf16={k for k in cls.ckpt if k.endswith("_proj.weight") or "experts" in k})
        (cls.root / "vocab.bin").write_bytes(np.arange(5, dtype=np.int32).tobytes())
        for src, out in (("--gguf", "model.gguf"), ("--safetensors", "head.safetensors")):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = M.main([src, str(cls.root / out), "--out", str(cls.root / ("rt" + src)),
                             "--draft-vocab", str(cls.root / "vocab.bin")])
            assert rc == 0, (src, rc)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_files_are_the_ggufs(self):
        a, b = self.root / "rt--gguf", self.root / "rt--safetensors"
        for name in ("dense.txt", "dense.bin", "experts.bin", "draft_vocab.bin"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), name)

    def test_a_norm_gets_its_one(self):
        dense = read_rt(self.root / "rt--safetensors")
        got = np.frombuffer(dense["pre_fc_norm_embedding.weight"][3], dtype=np.float32)
        np.testing.assert_array_equal(got, self.ckpt["mtp.pre_fc_norm_embedding.weight"] + np.float32(1.0))
        self.assertGreater(float(got.mean()), 0.9)

    def refused(self, path, *want):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = M.main(["--safetensors", str(path), "--out", str(self.root / "no")])
        self.assertEqual(rc, 1)
        for w in want:
            self.assertIn(w, err.getvalue())
        self.assertFalse((self.root / "no").exists())

    def test_refuses_what_is_not_an_mtp_checkpoint(self):
        less = {k: v for k, v in self.ckpt.items() if k != "mtp.fc_hidden.weight"}
        write_safetensors(self.root / "less.safetensors", less)
        self.refused(self.root / "less.safetensors", "has no mtp.fc_hidden.weight")
        (self.root / "junk.safetensors").write_bytes(b"GGUF" + bytes(64))
        self.refused(self.root / "junk.safetensors", "not a safetensors file")
        odd = dict(self.ckpt)
        odd["mtp.layers.0.mlp.experts.gate_up_proj"] = odd["mtp.layers.0.mlp.experts.gate_up_proj"][:, :-1]
        write_safetensors(self.root / "odd.safetensors", odd)
        self.refused(self.root / "odd.safetensors", "not a gate half and an up half")
        bad = dict(self.ckpt)
        bad["mtp.fc_embedding.weight"] = np.full((N, N), np.nan, dtype=np.float32)
        write_safetensors(self.root / "nan.safetensors", bad)
        self.refused(self.root / "nan.safetensors", "not finite")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            M.main(["--gguf", "a", "--safetensors", "b", "--out", "c"])


if __name__ == "__main__":
    unittest.main()

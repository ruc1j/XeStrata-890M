# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/qwen4_split_gguf.py: the trunk view keeps every source row and only the trunk; run
python -m unittest discover -s tools -p test_qwen4_split_gguf.py."""
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import gguf_reader as G  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
import iq_pack  # noqa: E402
import qwen4_split_gguf as S  # noqa: E402

TYPE_ID = {name: i for i, name in G.GGML_TYPES.items()}
# a small model of the published file's layout: 4 trunk layers (0-2 GDN, 3 full attention) and the MTP block blk.4
N, STATE, GROUP, INNER, HC, LR, TRUNK, FF, EXPERTS = 256, 4, 2, 8, 2, 4, 4, 32, 2
QKV, BETA = 2 * STATE * GROUP + INNER, INNER // STATE


def tensor_bytes(type_name: str, shape: list) -> bytes:
    elems, per = G.BLOCK_GEOMETRY[type_name]
    n = 1
    for d in shape:
        n *= d
    return os.urandom(n // elems * per)


def write_gguf(path: Path, kvs: list, tensors: list, align: int = 32) -> None:
    """kvs: (key, GGUF type name, value); tensors: (name, shape, type name, bytes).  Any tensor type, unlike
    GGUFWriter."""
    w = GGUFWriter()
    body = bytearray(struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(tensors), len(kvs)))
    for key, type_name, value in kvs:
        body += w._kv_bytes(key, type_name, value)
    offset = 0
    for name, shape, type_name, data in tensors:
        body += struct.pack("<Q", len(name)) + name.encode()
        body += struct.pack("<I%dQIQ" % len(shape), len(shape), *shape, TYPE_ID[type_name], offset)
        offset = (offset + len(data) + align - 1) // align * align
    body += b"\0" * (-len(body) % align)
    for _, _, _, data in tensors:
        body += data + b"\0" * (-len(data) % align)
    path.write_bytes(bytes(body))


def model_kvs(blocks: int = TRUNK + 1, n_mtp: int = 1, extra: tuple = ()) -> list:
    p = "qwen4exp."
    kvs = [("general.architecture", "string", "qwen4exp"), ("general.name", "string", "split fixture"),
           (p + "block_count", "u32", blocks), (p + "embedding_length", "u32", N),
           (p + "ssm.state_size", "u32", STATE), (p + "ssm.group_count", "u32", GROUP),
           (p + "ssm.inner_size", "u32", INNER),
           (p + "hyper_connection.count", "u32", HC), (p + "hyper_connection.low_rank", "u32", LR),
           (p + "full_attention_interval", "u32", 4),
           (p + "attention.compress_ratios", "array:i32", [4 if i % 4 == 3 else 0 for i in range(blocks)]),
           (p + "attention.recurrent_layers", "array:bool", [i % 4 != 3 for i in range(blocks)]),
           (p + "attention.head_count_kv", "array:u32", [2 if i % 4 == 3 else 0 for i in range(blocks)]),
           (p + "rope.dimension_sections", "array:i32", [1, 2, 3, 4, 5][:blocks - 1]),     # not per block
           ("tokenizer.ggml.token_type", "array:i32", [1] * blocks),                       # not the architecture's
           ("tokenizer.ggml.pre", "string", "qwen4"), ("tokenizer.ggml.tokens", "array:string", ["a", "b", "c"])]
    if n_mtp:
        kvs.insert(3, (p + "nextn_predict_layers", "u32", n_mtp))
    return kvs + list(extra)


def layer_tensors(layer: int, gdn: bool) -> list:
    b = "blk.%d." % layer
    t = [(b + "attn_norm.weight", [N], "F32"),
         (b + "hc_attn_down_inject.weight", [HC * N, LR + HC], "Q8_0"),
         (b + "hc_ffn_down_inject.weight", [HC * N, LR + HC], "F32"),
         (b + "hc_attn_up.weight", [LR, HC * N], "BF16"),
         (b + "ffn_gate_inp.weight", [N, EXPERTS], "F32"),
         (b + "ffn_gate_exps.weight", [N, FF, EXPERTS], "Q4_K"), (b + "ffn_up_exps.weight", [N, FF, EXPERTS], "Q4_K"),
         (b + "ffn_down_exps.weight", [FF, N, EXPERTS], "Q8_0")]
    if gdn:
        t += [(b + "attn_qkv_gate.weight", [N, QKV + INNER], "Q4_K"),
              (b + "ssm_beta_alpha.weight", [N, 2 * BETA], "BF16"), (b + "ssm_out.weight", [N, INNER], "Q8_0")]
    else:
        t += [(b + "attn_q.weight", [N, 64], "IQ4_XS")]
    return [(n, s, ty, tensor_bytes(ty, s)) for n, s, ty in t]


def model_tensors(blocks: int = TRUNK + 1) -> list:
    t = [("token_embd.weight", [N, 3], "Q8_0", tensor_bytes("Q8_0", [N, 3]))]
    for layer in range(blocks):
        t += layer_tensors(layer, layer % 4 != 3)
    return t


def read_tensors(path: Path) -> dict:
    g = G.GGUFFile(path)
    raw = path.read_bytes()
    out = {}
    for t in g.tensors:
        assert t.offset % g.alignment == 0, t.name
        at = g.data_start + t.offset
        out[t.name] = (list(t.shape), t.type_name, raw[at:at + (t.expected_bytes() or 0)])
    return out


class TrunkViewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, tensors=None, kvs=None, name="model.gguf") -> Path:
        p = self.dir / name
        write_gguf(p, model_kvs() if kvs is None else kvs, model_tensors() if tensors is None else tensors)
        return p

    def test_keeps_every_source_row_and_only_the_trunk(self):
        src_tensors = model_tensors()
        src, out = self.source(src_tensors), self.dir / "trunk.gguf"
        pl = S.write(src, out, quiet=True)
        self.assertEqual((pl["trunk"], pl["n_mtp"], pl["n_split"]), (TRUNK, 1, 2 * 3 + 2 * TRUNK))
        got, by_name = read_tensors(out), {n: (s, ty, d) for n, s, ty, d in src_tensors}
        rows = {"attn_qkv_gate": [("attn_qkv", 0, QKV), ("attn_gate", QKV, QKV + INNER)],
                "ssm_beta_alpha": [("ssm_beta", 0, BETA), ("ssm_alpha", BETA, 2 * BETA)],
                "hc_attn_down_inject": [("hc_attn_down", 0, LR), ("hc_attn_inject", LR, LR + HC)],
                "hc_ffn_down_inject": [("hc_ffn_down", 0, LR), ("hc_ffn_inject", LR, LR + HC)]}
        want = {}
        for name, (shape, ty, data) in by_name.items():
            if name.startswith("blk.%d." % TRUNK):
                continue                                   # the MTP block
            stem = name.split(".")[-2]
            if stem not in rows:
                want[name] = (shape, ty, data)
                continue
            row = len(data) // shape[1]
            for part, r0, r1 in rows[stem]:
                want[name.replace(stem, part)] = ([shape[0], r1 - r0], ty, data[r0 * row:r1 * row])
        self.assertEqual(sorted(got), sorted(want))
        for name in want:
            self.assertEqual(got[name], want[name], name)
        # the parts of a merged tensor are its rows in order, nothing lost and nothing twice
        merged = by_name["blk.0.attn_qkv_gate.weight"][2]
        self.assertEqual(got["blk.0.attn_qkv.weight"][2] + got["blk.0.attn_gate.weight"][2], merged)

    def test_metadata_is_the_trunks_and_otherwise_unchanged(self):
        extra = (("split.no", "u16", 0), ("split.count", "u16", 1), ("split.tensors.count", "i32", 99),
                 ("general.alignment", "u32", 64))
        src, out = self.dir / "model.gguf", self.dir / "trunk.gguf"
        write_gguf(src, model_kvs(extra=extra), model_tensors(), align=64)
        S.write(src, out, quiet=True)
        g, md = G.GGUFFile(out), G.GGUFFile(src).metadata
        self.assertEqual(g.alignment, 64)
        self.assertEqual(g.metadata["qwen4exp.block_count"], TRUNK)
        self.assertEqual(g.metadata["qwen4exp.attention.compress_ratios"], [0, 0, 0, 4])
        self.assertEqual(g.metadata["qwen4exp.attention.recurrent_layers"], [True, True, True, False])
        self.assertEqual(g.metadata["qwen4exp.attention.head_count_kv"], [0, 0, 0, 2])
        self.assertEqual(g.metadata["qwen4exp.rope.dimension_sections"], [1, 2, 3, 4])
        self.assertEqual(g.metadata["tokenizer.ggml.token_type"], [1] * (TRUNK + 1))
        dropped = {"qwen4exp.nextn_predict_layers", "split.no", "split.count", "split.tensors.count"}
        self.assertEqual(set(g.metadata), set(md) - dropped)
        changed = {"qwen4exp.block_count", "qwen4exp.attention.compress_ratios", "qwen4exp.attention.recurrent_layers",
                   "qwen4exp.attention.head_count_kv"}
        _, a = S.scan_kv(src)
        _, b = S.scan_kv(out)
        types = {r["key"]: (r["type"], r.get("elem")) for r in a}
        raw_a, raw_b = src.read_bytes(), out.read_bytes()
        for r in b:                                        # the value types too, which GGUFFile does not show
            self.assertEqual((r["type"], r.get("elem")), types[r["key"]], r["key"])
            if r["key"] not in changed:
                ra = next(x for x in a if x["key"] == r["key"])
                self.assertEqual(raw_b[r["start"]:r["end"]], raw_a[ra["start"]:ra["end"]], r["key"])
        self.assertEqual(len(read_tensors(out)), len(G.GGUFFile(out).tensors))

    def test_shards_are_gathered_and_the_ple_table_stays(self):
        tensors = model_tensors()
        first, second = self.dir / "m-00001-of-00002.gguf", self.dir / "m-00002-of-00002.gguf"
        ple = ("per_layer_token_embd.weight", [N // 8, 64], "IQ4_NL", tensor_bytes("IQ4_NL", [N // 8, 64]))
        write_gguf(first, model_kvs(extra=(("split.no", "u16", 0), ("split.count", "u16", 2))), tensors[:20])
        write_gguf(second, [("split.no", "u16", 1), ("split.count", "u16", 2)], tensors[20:] + [ple])
        out = self.dir / "trunk.gguf"
        pl = S.write(first, out, quiet=True)
        self.assertEqual(pl["ple_in"], second)
        got = read_tensors(out)
        self.assertNotIn("per_layer_token_embd.weight", got)
        self.assertIn("blk.3.attn_q.weight", got)          # from shard 2
        self.assertNotIn("split.count", G.GGUFFile(out).metadata)
        second.unlink()
        with self.assertRaisesRegex(S.SplitError, "missing model shards"):
            S.write(first, out, quiet=True)

    def test_a_table_published_apart_is_not_a_missing_shard(self):
        # ISTA-DASLab's GSQ-RCO builds: shard 1 of 2 holds every tensor but the n-gram table, which is one file for
        # every build under a name of its own
        tensors = model_tensors()
        first = self.dir / "m-00001-of-00002.gguf"
        split = (("split.no", "u16", 0), ("split.count", "u16", 2))
        write_gguf(first, model_kvs(extra=split + (("split.tensors.count", "i32", len(tensors) + 1),)), tensors)
        out = self.dir / "trunk.gguf"
        pl = S.write(first, out, quiet=True)
        self.assertIsNone(pl["ple_in"])
        self.assertIn("blk.3.attn_q.weight", read_tensors(out))
        self.assertEqual(S.shard_paths(first), [first])
        # a shard that lacks more than the table, or says nothing of the set's size, is still an unfinished download
        for count in (len(tensors) + 2, None):
            extra = split + ((("split.tensors.count", "i32", count),) if count else ())
            write_gguf(first, model_kvs(extra=extra), tensors)
            with self.assertRaisesRegex(S.SplitError, "missing model shards .*m-00002-of-00002.gguf"):
                S.write(first, out, quiet=True)
        # and so is a set whose first shard is the one that is not there
        second = self.dir / "m-00002-of-00002.gguf"
        first.rename(second)
        with self.assertRaisesRegex(S.SplitError, "missing model shards .*m-00001-of-00002.gguf"):
            S.shard_paths(first)

    def test_refuses_what_it_cannot_cut(self):
        out = self.dir / "trunk.gguf"
        with self.assertRaisesRegex(S.SplitError, "not a qwen4exp file"):
            other = [("general.architecture", "string", "qwen35moe")] + model_kvs()[1:]
            S.write(self.source(kvs=other, name="a.gguf"), out, True)
        bad = [t for t in model_tensors() if t[0] != "blk.0.attn_qkv_gate.weight"]
        shape = [N, QKV + INNER + 1]
        bad.append(("blk.0.attn_qkv_gate.weight", shape, "Q4_K", tensor_bytes("Q4_K", shape)))
        with self.assertRaisesRegex(S.SplitError, r"blk\.0\.attn_qkv_gate\.weight has 33 rows, the metadata gives 32 "
                                                  r"\(24 attn_qkv \+ 8 attn_gate\)"):
            S.write(self.source(bad, name="b.gguf"), out, True)
        twice = model_tensors() + [("blk.0.attn_gate.weight", [N, INNER], "Q4_K", tensor_bytes("Q4_K", [N, INNER]))]
        with self.assertRaisesRegex(S.SplitError, "in the model twice"):
            S.write(self.source(twice, name="c.gguf"), out, True)
        with self.assertRaisesRegex(S.SplitError, "leaves no trunk"):
            S.write(self.source(kvs=model_kvs(n_mtp=TRUNK + 1), name="d.gguf"), out, True)
        self.assertFalse(out.exists())
        self.assertFalse(out.with_name(out.name + ".tmp").exists())
        done = self.dir / "done.gguf"
        S.write(self.source(name="e.gguf"), done, True)
        with self.assertRaisesRegex(S.SplitError, "the engine's layout already"):
            S.write(done, out, True)
        with self.assertRaisesRegex(S.SplitError, "one of the model's own shards"):
            S.write(self.dir / "e.gguf", self.dir / "e.gguf", True)

    def test_llama_cpps_reader_sees_the_same_rows(self):
        try:
            from _paths import add_gguf_py
            add_gguf_py()
            import gguf
        except (SystemExit, ImportError):
            self.skipTest("llama.cpp's gguf-py not found: run setup.py or set XESTRATA_GGUF_PY")
        src_tensors = model_tensors()
        src, out = self.source(src_tensors), self.dir / "trunk.gguf"
        S.write(src, out, quiet=True)
        r = gguf.GGUFReader(str(out))
        self.assertEqual(r.fields["qwen4exp.block_count"].contents(), TRUNK)
        self.assertNotIn("qwen4exp.nextn_predict_layers", r.fields)
        rows = {t.name: (t.tensor_type.name, [int(d) for d in t.shape], t.data.tobytes()) for t in r.tensors}
        merged = next(d for n, _, _, d in src_tensors if n == "blk.1.ssm_beta_alpha.weight")
        self.assertEqual(rows["blk.1.ssm_beta.weight"], ("BF16", [N, BETA], merged[:len(merged) // 2]))
        self.assertEqual(rows["blk.1.ssm_alpha.weight"], ("BF16", [N, BETA], merged[len(merged) // 2:]))
        merged = next(d for n, _, _, d in src_tensors if n == "blk.3.hc_attn_down_inject.weight")
        self.assertEqual(rows["blk.3.hc_attn_down.weight"][2] + rows["blk.3.hc_attn_inject.weight"][2], merged)

    def test_the_packer_takes_the_view_and_refuses_the_published_layout(self):
        src, out = self.source(), self.dir / "trunk.gguf"
        self.assertIn("qwen4_split_gguf.py", iq_pack.merged_layout(iq_pack.Model(src)))
        # the published file's expert table is the trunk's: the MTP block's experts are not a routing layer
        layout = iq_pack.expert_layout(iq_pack.Model(src), src)
        self.assertEqual([row[0] for row in layout[0]], list(range(TRUNK)))
        S.write(src, out, quiet=True)
        view = iq_pack.Model(out)
        self.assertIsNone(iq_pack.merged_layout(view))
        self.assertEqual([row[0] for row in iq_pack.expert_layout(view, out)[0]], list(range(TRUNK)))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/qwen4_mtp_rt.py - the MTP draft layer's runtime files (--mtp) from a qwen4exp file's in-file MTP block.

The published Qwen4-35B-A3B files (llama.cpp's layout) carry one multi-token-prediction block after the trunk,
`blk.<trunk>.*` with its `nextn.*` tensors (`nextn_predict_layers` 1).  The engine's draft layer (src/core/mtp.cpp)
reads the files tools/mtp_rt.py writes for Qwen3.8-Flash-Next from that model's checkpoint; this writes the same files
from the in-file block, at the file's own widths:

  experts.bin      the routed experts as Q2_0 blobs (include/strata/kernels/cpu/expert.hpp's layout): the draft
                   layer's grouped kernel reads Q2_0 only, so the block's experts (Q5_K in UD-IQ4_XS) are dequantized
                   and quantized again with tools/mtp_pack.py's per-block scale search.
  dense.bin        the projections as Q8_0 (fc_embedding, fc_hidden, q/k/v/o, the shared expert), the
                   hyper-connections and the routers as BF16, the RMSNorm weights as F32 as the file has them
                   (llama.cpp's converter already stores 1 + w, which tools/mtp_rt.py adds to the checkpoint's w).
  dense.txt        one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
  draft_vocab.bin  the draft head's token subset, a copy of --draft-vocab (Qwen4 and Qwen3.8 share the vocabulary).

The names are the checkpoint's, as tools/mtp_rt.py writes them: `nextn.eh_proj` [2N -> N] is cut by input column into
fc_embedding (the first N: the embedding's half of llama.cpp's concat) and fc_hidden; `hc_*_down_inject` into the down
rows and the inject rows (llama.cpp's order, as in tools/qwen4_split_gguf.py); `nextn.hc_head_*` is the final mixer
(hyper_connection_mixer).  The indexer's tensors are left out: the draft layer attends densely and never reads them.
These choices only change the drafts; the verify window decides every emitted token.

    python tools/qwen4_mtp_rt.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out <dir>

`--gguf` is the published file's shard 1 (the other shards are found beside it; a build whose n-gram table is a
file of its own name needs no copy of the table there), not the trunk view
tools/qwen4_split_gguf.py writes: that one leaves the MTP block out.  A file that holds the MTP block alone works the
same (Unsloth's MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf, the block it replaced on 2026-12-07: its block_count and
nextn_predict_layers are the model's).  `--safetensors <file>` takes the block from a checkpoint's safetensors file
instead (its `mtp.*` tensors, as in a Hugging Face Qwen4 checkpoint or a file of a retrained draft head alone; upstream
Strata 6293196f5's source): the conversions llama.cpp's converter makes are made here.  Run the engine built at the
file's shape (-DSTRATA_GEOMETRY=q4_lite for Qwen4-35B-A3B) with `--mtp <dir>`; it refuses a directory made for other
widths.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import struct
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf import quants  # noqa: E402
import mtp_pack  # noqa: E402
import mtp_rt  # noqa: E402
from qwen4_split_gguf import SplitError, shard_paths  # noqa: E402

ALIGN = 256          # dense.bin's tensor alignment (tools/mtp_rt.py's)
DEFAULT_VOCAB = HERE.parent / "data" / "draft_vocab.bin"


class MtpError(Exception):
    """The file has no MTP block this tool can read; the message says why."""


def field(reader: Any, key: str) -> Any:
    """A scalar metadata value, or None."""
    f = reader.fields.get(key)
    if f is None or not f.data:
        return None
    v = f.parts[f.data[0]]
    return v.tobytes().decode("utf-8") if f.types and f.types[0] == gguf.GGUFValueType.STRING else v[0].item()


def as_f32(t: Any) -> np.ndarray:
    """A tensor's values as float32, in numpy's order of GGUF's reversed dimensions ([ne1, ne0] for a matrix)."""
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(t.data, dtype=np.float32)
    return quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32, copy=False)


def bf16_bytes(x: np.ndarray) -> bytes:
    """float32 -> BF16, round to nearest even (exact for values that are BF16 already, as the routers' F32 are)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def split_eh(w: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """nextn.eh_proj [n rows, 2n cols] -> (fc_embedding, fc_hidden): llama.cpp concatenates enorm(embedding) first."""
    return w[:, :n], w[:, n:]


def find_block(readers: list[Any]) -> tuple[str, dict[str, Any], int]:
    """(the architecture, the MTP block's tensors by their name after `blk.<l>.`, l)."""
    arch = field(readers[0], "general.architecture")
    if arch is None:
        raise MtpError("the first shard has no general.architecture")
    p = arch + "."
    blocks, n_mtp = field(readers[0], p + "block_count"), field(readers[0], p + "nextn_predict_layers")
    if not n_mtp:
        raise MtpError("%snextn_predict_layers is missing or 0: the file has no MTP block (a trunk view from "
                       "tools/qwen4_split_gguf.py has none either; give the published shard 1)" % p)
    if n_mtp != 1 or blocks is None or blocks <= n_mtp:
        raise MtpError("%sblock_count = %r with nextn_predict_layers = %r: one MTP block after a trunk is what the "
                       "draft layer runs" % (p, blocks, n_mtp))
    layer = blocks - n_mtp
    prefix = "blk.%d." % layer
    found: dict[str, Any] = {}
    for r in readers:
        for t in r.tensors:
            if t.name.startswith(prefix):
                found[t.name[len(prefix):]] = t
    if "nextn.eh_proj.weight" not in found:
        raise MtpError("blk.%d has no nextn.eh_proj.weight: it is not an MTP block" % layer)
    return arch, found, layer


def widths(b: dict[str, Any]) -> dict[str, int]:
    """The block's widths, from its tensors' shapes (GGUF ne order: input first)."""
    def ne(name: str) -> list[int]:
        if name not in b:
            raise MtpError("the MTP block has no %s" % name)
        return [int(x) for x in b[name].shape]
    n = ne("nextn.enorm.weight")[0]
    hcn = ne("nextn.hnorm.weight")[0]
    if hcn % n:
        raise MtpError("nextn.hnorm.weight has %d values, not a multiple of the width %d" % (hcn, n))
    hc, lr = hcn // n, ne("nextn.hc_head_down.weight")[1]
    gate = ne("ffn_gate_exps.weight")
    if gate[0] != n or len(gate) != 3:
        raise MtpError("ffn_gate_exps.weight is %r, not [%d, ff, experts]" % (gate, n))
    w = {"n": n, "hc": hc, "lr": lr, "ff": gate[1], "ne": gate[2]}
    for name, want in (("nextn.eh_proj.weight", [2 * n, n]), ("hc_attn_down_inject.weight", [hcn, lr + hc]),
                       ("hc_ffn_down_inject.weight", [hcn, lr + hc]), ("ffn_up_exps.weight", [n, w["ff"], w["ne"]]),
                       ("ffn_down_exps.weight", [w["ff"], n, w["ne"]])):
        if ne(name) != want:
            raise MtpError("%s is %r, expected %r" % (name, ne(name), want))
    if n % 64 or w["ff"] % 64:
        raise MtpError("the width %d and the expert width %d must be multiples of 64 (Q2_0 blocks)" % (n, w["ff"]))
    return w


class CheckpointTensor:
    """A checkpoint tensor in the shape find_block's GGUF tensors have: float32 values, GGUF's dimension order."""
    tensor_type = gguf.GGMLQuantizationType.F32

    def __init__(self, data: np.ndarray):
        self.data = data
        self.shape = list(data.shape)[::-1]


def safetensors_block(path: pathlib.Path) -> dict[str, Any]:
    """The MTP block of a checkpoint's safetensors file (the `mtp.*` tensors of a Hugging Face Qwen4 checkpoint, or a
    file of them alone: a retrained draft head), under the names the block has in a GGUF.  What llama.cpp's converter
    does to them is done here: the RMSNorm weights get their 1 added, fc_embedding and fc_hidden are one eh_proj (the
    embedding's half first), a hyper-connection's down rows and inject rows are one tensor, and the experts' fused
    gate_up_proj is cut into its gate half and its up half.  The indexer's tensors are not read."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise MtpError("%s is not a safetensors file" % path.name)
        (n_head,) = struct.unpack("<Q", head)
        if n_head > 64 << 20:
            raise MtpError("%s is not a safetensors file (a header of %d bytes)" % (path.name, n_head))
        try:
            meta = json.loads(f.read(n_head).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise MtpError("%s is not a safetensors file (its header is not JSON)" % path.name) from None
        base = 8 + n_head

        def load(key: str, ndim: int) -> np.ndarray:
            t = meta.get(key)
            if not isinstance(t, dict):
                raise MtpError("%s has no %s: not a Qwen4 MTP block's checkpoint" % (path.name, key))
            shape = [int(x) for x in t["shape"]]
            lo, hi = t["data_offsets"]
            f.seek(base + lo)
            raw = f.read(hi - lo)
            if t["dtype"] == "BF16":
                x = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif t["dtype"] in ("F16", "F32"):
                x = np.frombuffer(raw, dtype=np.float16 if t["dtype"] == "F16" else np.float32).astype(np.float32)
            else:
                raise MtpError("%s is %s: BF16, F16 or F32 is what this reads" % (key, t["dtype"]))
            if len(shape) != ndim or x.size != int(np.prod(shape)):
                raise MtpError("%s is %r in %d values, not a tensor of %d dimensions" % (key, shape, x.size, ndim))
            if not np.isfinite(x).all():
                raise MtpError("%s holds values that are not finite" % key)
            return x.reshape(shape)

        def norm(key: str) -> np.ndarray:
            return load(key, 1) + np.float32(1.0)

        m, lay = "mtp.", "mtp.layers.0."
        b: dict[str, np.ndarray] = {
            "nextn.eh_proj.weight": np.concatenate([load(m + "fc_embedding.weight", 2),
                                                    load(m + "fc_hidden.weight", 2)], axis=1),
            "nextn.enorm.weight": norm(m + "pre_fc_norm_embedding.weight"),
            "nextn.hnorm.weight": norm(m + "pre_fc_norm_hidden.weight"),
            "nextn.hc_head_norm.weight": norm(m + "hyper_connection_mixer.hc_norm.weight"),
            "nextn.hc_head_down.weight": load(m + "hyper_connection_mixer.input_mix_weight_down.weight", 2),
            "nextn.hc_head_up.weight": load(m + "hyper_connection_mixer.input_mix_weight_up.weight", 2)}
        for dst, src in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            b[dst + "_down_inject.weight"] = np.concatenate([load(lay + src + ".input_mix_weight_down.weight", 2),
                                                             load(lay + src + ".block_inject_weight.weight", 2)])
            b[dst + "_norm.weight"] = norm(lay + src + ".hc_norm.weight")
            b[dst + "_up.weight"] = load(lay + src + ".input_mix_weight_up.weight", 2)
        for dst, src in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
            b[dst + ".weight"] = load(lay + "self_attn." + src + ".weight", 2)
        b["attn_q_norm.weight"] = norm(lay + "self_attn.q_norm.weight")
        b["attn_k_norm.weight"] = norm(lay + "self_attn.k_norm.weight")
        b["ffn_gate_inp.weight"] = load(lay + "mlp.gate.weight", 2)
        b["ffn_gate_inp_shexp.weight"] = load(lay + "mlp.shared_expert_gate.weight", 2)
        for part in ("gate", "up", "down"):
            b["ffn_%s_shexp.weight" % part] = load(lay + "mlp.shared_expert.%s_proj.weight" % part, 2)
        gate_up = load(lay + "mlp.experts.gate_up_proj", 3)
        if gate_up.shape[1] % 2:
            raise MtpError("mlp.experts.gate_up_proj is %r: its rows are not a gate half and an up half"
                           % list(gate_up.shape))
        ff = gate_up.shape[1] // 2
        b["ffn_gate_exps.weight"], b["ffn_up_exps.weight"] = gate_up[:, :ff], gate_up[:, ff:]
        b["ffn_down_exps.weight"] = load(lay + "mlp.experts.down_proj", 3)
    return {k: CheckpointTensor(np.ascontiguousarray(v)) for k, v in b.items()}


def dense_plan(b: dict[str, Any], w: dict[str, int]) -> list[tuple[str, str, Any]]:
    """(the runtime name, its kind, a function giving its float32 rows) in dense.txt's order."""
    n, lr = w["n"], w["lr"]
    eh: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def eh_part(i: int) -> Any:
        def get() -> np.ndarray:
            if not eh:
                eh["parts"] = split_eh(as_f32(b["nextn.eh_proj.weight"]), n)
            return eh["parts"][i]
        return get

    def whole(name: str) -> Any:
        return lambda: as_f32(b[name])

    def rows(name: str, r0: int, r1: int) -> Any:
        return lambda: as_f32(b[name])[r0:r1]

    plan: list[tuple[str, str, Any]] = [
        ("fc_embedding.weight", "q8_0", eh_part(0)),
        ("fc_hidden.weight", "q8_0", eh_part(1)),
        ("hyper_connection_mixer.hc_norm.weight", "f32", whole("nextn.hc_head_norm.weight")),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", whole("nextn.hc_head_down.weight")),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", whole("nextn.hc_head_up.weight"))]
    for rt, src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        di = src + "_down_inject.weight"
        plan += [(rt + ".block_inject_weight.weight", "bf16", rows(di, lr, lr + w["hc"])),
                 (rt + ".hc_norm.weight", "f32", whole(src + "_norm.weight")),
                 (rt + ".input_mix_weight_down.weight", "bf16", rows(di, 0, lr)),
                 (rt + ".input_mix_weight_up.weight", "bf16", whole(src + "_up.weight"))]
    plan += [("mlp.gate.weight", "bf16", whole("ffn_gate_inp.weight")),
             ("mlp.shared_expert.down_proj.weight", "q8_0", whole("ffn_down_shexp.weight")),
             ("mlp.shared_expert.gate_proj.weight", "q8_0", whole("ffn_gate_shexp.weight")),
             ("mlp.shared_expert.up_proj.weight", "q8_0", whole("ffn_up_shexp.weight")),
             ("mlp.shared_expert_gate.weight", "bf16", lambda: as_f32(b["ffn_gate_inp_shexp.weight"]).reshape(1, -1)),
             ("self_attn.k_norm.weight", "f32", whole("attn_k_norm.weight")),
             ("self_attn.k_proj.weight", "q8_0", whole("attn_k.weight")),
             ("self_attn.o_proj.weight", "q8_0", whole("attn_output.weight")),
             ("self_attn.q_norm.weight", "f32", whole("attn_q_norm.weight")),
             ("self_attn.q_proj.weight", "q8_0", whole("attn_q.weight")),
             ("self_attn.v_proj.weight", "q8_0", whole("attn_v.weight")),
             ("pre_fc_norm_embedding.weight", "f32", whole("nextn.enorm.weight")),
             ("pre_fc_norm_hidden.weight", "f32", whole("nextn.hnorm.weight"))]
    return plan


def write_dense(b: dict[str, Any], w: dict[str, int], out: pathlib.Path) -> list[str]:
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, get in dense_plan(b, w):
            x = get()
            if kind == "f32":
                x = x.reshape(1, -1)
                raw = np.ascontiguousarray(x, dtype=np.float32).tobytes()
            else:
                x = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
                if kind == "q8_0" and x.shape[1] % 32:
                    raise MtpError("%s has %d columns, not a multiple of 32 (Q8_0)" % (name, x.shape[1]))
                raw = mtp_rt.q8_0(x) if kind == "q8_0" else bf16_bytes(x)
            pad = (-off) % ALIGN
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append("%s %s %d %d %d %d" % (name, kind, x.shape[0], x.shape[1], off, len(raw)))
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def write_experts(b: dict[str, Any], w: dict[str, int], out: pathlib.Path, log: bool = True) -> int:
    """experts.bin: expert e's gate and up rows ([ff, n] each) and down rows ([n, ff]) as one Q2_0 blob."""
    n, ff, ne = w["n"], w["ff"], w["ne"]
    gate, up, down = (b[k] for k in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))

    def expert(t: Any, e: int, rows: int, cols: int) -> np.ndarray:
        raw = np.asarray(t.data)[e]
        x = (np.asarray(raw, dtype=np.float32) if t.tensor_type == gguf.GGMLQuantizationType.F32
             else quants.dequantize(raw, t.tensor_type))
        return mtp_pack.q2_0(x.reshape(rows, cols)).reshape(rows, cols // 64 * 18)

    total = 0
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            gu = np.concatenate([expert(gate, e, ff, n), expert(up, e, ff, n)])
            blob = mtp_rt.blob_of(gu, expert(down, e, n, ff), n, ff)
            f.write(blob)
            total += len(blob)
            if log and (e + 1) % 32 == 0:
                print("  experts %d/%d" % (e + 1, ne), flush=True)
    return total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", help="the published file's shard 1, or a file of the MTP block alone")
    src.add_argument("--safetensors", help="a checkpoint's safetensors file that holds the MTP block's mtp.* tensors")
    ap.add_argument("--out", required=True, help="the directory to write (--mtp's argument)")
    ap.add_argument("--draft-vocab", default=str(DEFAULT_VOCAB),
                    help="the draft head's token subset to copy (default: data/draft_vocab.bin)")
    a = ap.parse_args(argv)
    try:
        if a.safetensors:
            arch, block, layer = "checkpoint", safetensors_block(pathlib.Path(a.safetensors)), -1
        else:
            readers = [gguf.GGUFReader(str(p)) for p in shard_paths(pathlib.Path(a.gguf))]
            arch, block, layer = find_block(readers)
        w = widths(block)
    except (MtpError, SplitError, OSError) as e:
        print("qwen4_mtp_rt: %s" % e, file=sys.stderr)
        return 1
    vocab = pathlib.Path(a.draft_vocab)
    if not vocab.is_file():
        print("qwen4_mtp_rt: %s is not a file" % vocab, file=sys.stderr)
        return 1
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("%s MTP block%s: width %d, %d streams, low rank %d, %d experts of %d" %
          (arch, "" if layer < 0 else " blk.%d" % layer, w["n"], w["hc"], w["lr"], w["ne"], w["ff"]))
    try:
        lines = write_dense(block, w, out)
        size = write_experts(block, w, out)
    except MtpError as e:
        print("qwen4_mtp_rt: %s" % e, file=sys.stderr)
        return 1
    shutil.copyfile(vocab, out / "draft_vocab.bin")
    print("experts.bin %d B, dense.bin %d tensors, draft_vocab.bin from %s -> %s" % (size, len(lines), vocab, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

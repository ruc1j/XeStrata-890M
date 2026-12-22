# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/session_tokens.py: a saved conversation's tokens from its file, and its replies as the model wrote them in the
prompts after a restart.

    python -m unittest serve.test_session_tokens -v
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.session_tokens import folder_files, recall_saved, recall_session, session_tokens  # noqa: E402
from serve.test_prompt_encoder import PieceTokenizer  # noqa: E402
from strata_tokenizer import PromptEncoder  # noqa: E402

IDS = [256, *b"user\nq", 257, 10, 256, *b"assistant\ncab", 257]        # "ab" in two pieces
TEXT = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\ncab<|im_end|>"


def ids_part(ids):
    return struct.pack(f"<Q{len(ids)}i", len(ids), *ids)


def session_file(ids):
    return b"STRSESS\x01" + struct.pack("<II", 1, 64) + bytes(48) + bytes(21 * 8) + ids_part(ids) + b"state"


def folder_file(ids, version=1):
    head = struct.pack("<I", 5) + b"print" + b"\x01" + bytes(8 if version == 2 else 0) + bytes(18 * 8) + ids_part(ids)
    return b"XSCV" + struct.pack("<IQ", version, len(head)) + head + b"state"


def plain_file(ids, form=b"4"):
    return b"XSPLAIN" + form + struct.pack("<Q", 3) + b"id!" + struct.pack("<q", len(ids)) + ids_part(ids) + b"state"


class SessionTokens(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)

    def write(self, name, data, age=0):
        path = self.dir / name
        path.write_bytes(data)
        os.utime(path, (1_000_000 - age, 1_000_000 - age))
        return str(path)

    def test_the_engines_files(self):
        for name, data in (("s.bin", session_file(IDS)), ("a.xsc", folder_file(IDS)), ("b.xsc", folder_file(IDS, 2)),
                           ("c.xsp", plain_file(IDS)), ("d.xsp", plain_file(IDS, b"1"))):
            with self.subTest(name=name):
                self.assertEqual(session_tokens(self.write(name, data)), IDS)

    def test_any_other_file_has_none(self):
        whole = folder_file(IDS)
        huge = session_file(IDS)[:64 + 21 * 8] + struct.pack("<Q", 1 << 60)
        for data in (b"", b"XSCV", b"GGUF" + bytes(500), whole[:-20], whole[:30], huge, plain_file(IDS)[:20]):
            with self.subTest(size=len(data)):
                self.assertEqual(session_tokens(self.write("x", data)), [])
        self.assertEqual(session_tokens(str(self.dir / "none")), [])

    def encoder(self, **kw):
        return PromptEncoder(PieceTokenizer(), as_written=True, stops=(257,), **kw)

    def engine(self, folder, cwd=None):
        return SimpleNamespace(spawn=("engine", ["--mtp", "m", "--conversation-save", folder], cwd, None))

    def test_a_folders_replies_come_back_after_a_restart(self):
        other = [256, *b"user\nab", 257, 10, 256, *b"assistant\nabab", 257]
        self.write("old.xsc", folder_file(IDS), age=50)
        self.write("new.xsp", plain_file(other))
        self.write("half.xsc.tmp", folder_file(IDS))
        self.assertEqual([os.path.basename(p) for p in folder_files(str(self.dir))], ["new.xsp", "old.xsc"])
        engine = self.engine(self.dir.name, str(self.dir.parent))
        enc = self.encoder()
        recall_saved(enc, engine).join(10)
        self.assertEqual(enc.encode(TEXT), IDS)
        self.assertEqual([e[2] for e in enc.entries], [IDS, other])
        enc = self.encoder(keep=1)                                                  # no more than it keeps
        recall_saved(enc, engine).join(10)
        self.assertEqual([e[2] for e in enc.entries], [other])

    def test_a_restored_session(self):
        svc = SimpleNamespace(prompts=self.encoder())
        recall_session(svc, self.write("s.bin", session_file(IDS)))
        self.assertEqual(svc.prompts.encode(TEXT), IDS)
        recall_session(SimpleNamespace(prompts=None), self.write("t.bin", session_file(IDS)))
        recall_session(SimpleNamespace(), str(self.dir / "none"))

    def test_nothing_to_read(self):
        engine = self.engine(str(self.dir / "none"))
        self.assertIsNone(recall_saved(PromptEncoder(PieceTokenizer()), engine))    # turned off
        self.assertIsNone(recall_saved(self.encoder(), SimpleNamespace()))
        self.assertIsNone(recall_saved(self.encoder(), SimpleNamespace(spawn=("e", ["--conversation-save"], None))))
        enc = self.encoder()
        recall_saved(enc, engine).join(10)                                          # no such folder yet
        self.assertFalse(enc.entries)


if __name__ == "__main__":
    unittest.main()

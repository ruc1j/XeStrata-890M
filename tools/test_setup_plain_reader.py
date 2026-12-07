# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A plain GGUF family's picture reader that cannot be fetched or checked does not stop the model's install
(setup.py's plain_reader_ready, upstream fffc7ec47): setup warns once and goes on with pictures off.  No GPU, no
download.

    python -m unittest tools.test_setup_plain_reader
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

MM = {"repo": "someone/some-model", "path": "mmproj-BF16.gguf", "size": 16, "sha256": "0" * 64}


class PlainReader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name) / "models"
        (self.models / "size").mkdir(parents=True)
        self.mmproj = self.models / "size" / MM["path"]
        self.a = argparse.Namespace(models_dir=str(self.models), gguf_dir=None)
        self.warned = []

    def ready(self, download, verify) -> bool:
        with mock.patch.object(setup, "download", download), mock.patch.object(setup, "verify_sha256", verify), \
                mock.patch.dict(setup.HF_REVISIONS, {MM["repo"]: "0123abc"}), \
                mock.patch.object(setup, "warn", lambda m="", *a: self.warned.append(str(m))), \
                mock.patch.object(setup, "ok", lambda *a, **k: None):
            return setup.plain_reader_ready(self.a, MM, self.mmproj)

    def test_a_reader_that_cannot_be_fetched_turns_pictures_off_and_says_so_once(self):
        def no_download(url, dst, what=None):
            raise SystemExit(1)                          # what setup.fail() ends with

        self.assertFalse(self.ready(no_download, mock.Mock()))
        self.assertEqual(len(self.warned), 1)
        self.assertIn(MM["path"], self.warned[0])
        self.assertIn("pictures are off", self.warned[0])

    def test_a_reader_that_fails_its_check_turns_pictures_off(self):
        self.mmproj.write_bytes(b"x" * 16)

        def bad(*a, **k):
            raise SystemExit(1)

        self.assertFalse(self.ready(lambda url, dst, what=None: None, bad))
        self.assertEqual(len(self.warned), 1)

    def test_a_reader_that_is_fetched_and_checked_is_used(self):
        fetched = []

        def fetch(url, dst, what=None):
            fetched.append(url)
            Path(dst).write_bytes(b"x" * 16)

        verify = mock.Mock()
        self.assertTrue(self.ready(fetch, verify))
        self.assertEqual(len(fetched), 1)
        self.assertTrue(fetched[0].endswith("/someone/some-model/resolve/0123abc/mmproj-BF16.gguf"), fetched[0])
        verify.assert_called_once()
        self.assertEqual(self.warned, [])


if __name__ == "__main__":
    unittest.main()

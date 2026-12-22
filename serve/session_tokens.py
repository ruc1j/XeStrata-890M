# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The tokens of a saved conversation, read from the head of its file.

The next prompt of a chat spells the model's replies in the model's own tokens (PromptEncoder.remember in
tools/strata_tokenizer.py).  The server knows those tokens from the replies it passed on; for a conversation another
run saved - a session file (/slots, the conversation cache exchange) or a file of the engine's --conversation-save
folder - they are in the file, before the state.
"""
from __future__ import annotations

import os
import struct
import threading

MAX_TOKENS = 1 << 24            # far more than any context: a larger count is a damaged file
EXTENSIONS = (".xsc", ".xsp")   # the conversation folder's files, of the two engines


def _count(f) -> int:
    n, = struct.unpack("<Q", f.read(8))
    if n > MAX_TOKENS:
        raise ValueError("too many tokens")
    return n


def session_tokens(path: str) -> list[int]:
    """The conversation's tokens in a file one of the engines wrote; [] for any other file."""
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic == b"STRSESS\x01":                 # src/core/conversation_file.cpp: a header of 64 bytes, then
                f.seek(64 + 18 * 8 + 3 * 8)             # the geometry, the layer range and cvec
            elif magic[:4] == b"XSCV":                  # src/core/conversation_disk.cpp: the version, the length
                version = magic[4]
                _, fingerprint = struct.unpack("<QI", f.read(12))
                f.seek(fingerprint + 1 + (8 if version == 2 else 0) + 18 * 8, os.SEEK_CUR)
            elif magic[:7] == b"XSPLAIN":               # src/program/plain_generate.cpp: the model's id, the length
                f.seek(_count(f) + 8, os.SEEK_CUR)
            else:
                return []
            n = _count(f)
            raw = f.read(n * 4)
            ids = struct.unpack(f"<{n}i", raw)
    except (OSError, ValueError, struct.error, IndexError):
        return []
    return list(ids)


def folder_files(folder: str) -> list[str]:
    """The conversation files of a --conversation-save folder, the last written first."""
    found = []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                if e.name.endswith(EXTENSIONS) and e.is_file(follow_symlinks=False):
                    found.append((e.stat().st_mtime, e.path))
    except OSError:
        pass
    return [path for _, path in sorted(found, reverse=True)]


def recall_session(svc, path: str) -> None:
    """After a restore: the prompt encoder knows the conversation as the engine holds it."""
    prompts = getattr(svc, "prompts", None)
    if prompts is not None:
        prompts.remember(session_tokens(path))


def recall_folder(prompts, folder: str) -> None:
    """The last written conversations of a folder into the prompt encoder, as many as it keeps, the newest last."""
    for path in reversed(folder_files(folder)[:prompts.keep]):
        prompts.remember(session_tokens(path))


def recall_saved(prompts, engine) -> threading.Thread | None:
    """recall_folder for the engine's --conversation-save folder, beside the model's loading."""
    args, cwd = (list(getattr(engine, "spawn", ())[1:3]) + [[], None])[:2]
    if not prompts.names or "--conversation-save" not in args[:-1]:
        return None
    folder = os.path.join(cwd or "", args[args.index("--conversation-save") + 1])
    t = threading.Thread(target=recall_folder, args=(prompts, folder), name="saved-replies", daemon=True)
    t.start()
    return t

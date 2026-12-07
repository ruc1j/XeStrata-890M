<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Qwen4-35B-A3B's chat protocol: test data

From [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at revision
`849378c8db0d4537b7c6731738147378729d8920`, unchanged, byte for byte (the files are as Qwen publishes them, three of
them with CRLF line endings; `.gitattributes` keeps the folder's line endings as they are):

| File | In the model's repository | SHA-256 |
| --- | --- | --- |
| `chat_template.jinja` | `tokenizer-compat/chat_template.jinja` | `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0` |
| `tokenizer_config.json` | `tokenizer-compat/tokenizer_config.json` | `316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9` |
| `generation_config.json` | `generation_config.json` | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |
| `LICENSE` | `LICENSE` (Apache-2.0) | `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` |

`golden.json` is not a file of the model's repository. It holds the prompts, as strings and as token ids, that the
repository's reference encoder (`encoding_qwen4.py`, Apache-2.0, of the same revision) writes for 15 conversations.
Upstream Strata made it (`terminal/tests/data/qwen4/golden.json` at commit
`08ba16b0b65a8bea23be6a3d48f53b4c5e612415`, SHA-256
`93dfeff16c1648eda0e40d824d181aa672d1e33bf8d8f476814e048882912842`, unchanged); the conversations are the `CASES` of
its `tools/qwen4_tok_intake.py`, which `serve/test_qwen4_dialect.py` carries. Neither the encoder nor the model's
tokenizer files are kept here.

Only tests read this folder: `serve/test_qwen4_dialect.py` and `serve/test_qwen4_render.py` render the template
through serve and compare the prompts with `golden.json`. The model's weights and the packages have none of it.

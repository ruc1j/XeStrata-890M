# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""#10201 (upstream's issue): what the server window says about a card that is nearly full.

The engine warns of a nearly full card ("226 MiB of VRAM free with everything loaded - LOW: requests may stall; add
--vram-reserve-mib 414 ...") only in its own log; the reporter ran an 8 GB card at that level for days.  These tests
pin that the server window (the one people read) says it too, once, with the engine's numbers (upstream 9a9d0c94f).
"""
import contextlib
import io
import threading
import time
import unittest
from pathlib import Path


class LowVramSaidInTheServerWindow(unittest.TestCase):
    """narrate_start reads the engine's log while it starts: the low-VRAM line is said once, a card with room is not."""

    def narrate(self, engine_lines):
        import tempfile
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("".join(ln + "\n" for ln in engine_lines), encoding="utf-8")
            done, out = threading.Event(), io.StringIO()
            with contextlib.redirect_stdout(out):
                t = threading.Thread(target=server.narrate_start, args=(str(log), 0, [], done, 100.0))
                t.start()
                time.sleep(1.5)                                  # the narrator polls the log every 0.5 s
                done.set()
                t.join(10)
        return out.getvalue()

    def test_a_nearly_full_card_is_said_once_with_the_engines_number(self):
        low = ("xestrata serve: 226 MiB of VRAM free with everything loaded - LOW: requests may stall; add "
               "--vram-reserve-mib 414 to the config's args (or lower --max-context)")
        said = self.narrate(["xestrata generate: session is up (engine 0.1.84)", low, low])
        self.assertEqual(said.count("only 226 MiB of video memory are free"), 1, said)
        self.assertIn("--vram-reserve-mib 414", said)

    def test_a_card_with_room_says_nothing(self):
        said = self.narrate(["xestrata serve: 740 MiB of VRAM free with everything loaded"])
        self.assertNotIn("video memory", said)


if __name__ == "__main__":
    unittest.main()

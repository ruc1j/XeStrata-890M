// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/stdin_lines.hpp - stdin's lines on a thread of their own, so that a STOP line reaches a request
// that is still running (the client went away, or pressed Esc).  The three engines' --serve each had a copy of this
// reader; the thread's name and its pinning to the auxiliary CPUs, which only generate.cpp had, are every
// engine's now (the constructor argument turns the pinning off where it hurts).
//
// The reader is detached and may sit in read(2) past QUIT (the server writes more, or closes stdin, while main
// returns and the process exits), so what it touches is shared with it, never the owner's locals: a line or EOF
// after QUIT locked a destroyed mutex (upstream 6339e861).
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

namespace strata::core {

class StdinLines {
public:
    struct Shared {
        std::atomic<bool> stop_req{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };

    /// starts the reader: the thread named xs-stdin, pinned to the auxiliary CPUs unless pin_aux is false
    explicit StdinLines(bool pin_aux = true);

    /// STOP sets it; the owner clears it between requests with clear_stale_stop (a STOP between requests ends nothing)
    std::atomic<bool>& stop() { return st_->stop_req; }
    /// Between requests, for the line just taken: a STOP read before that line is stale and is cleared.  A GEN / GENI
    /// line had the flag cleared by the reader as it was queued, in order with the lines read, so a STOP set by now
    /// came after the line and is for it: nothing is cleared (the owner used to clear after taking the line and its
    /// between-request work, and a STOP the server sent meanwhile was lost: the request ran to its last token;
    /// upstream 1a8001cf7).  Nor is it cleared while a GEN / GENI waits behind the line (SAVE, GEN and STOP read
    /// before SAVE is handled: the flag is that request's; upstream 7904b010e).  `admission`: the line is a batch
    /// slot's (BGEN), which can be queued while another slot's admission is being stopped: cleared as before.
    void clear_stale_stop(const std::string& line, bool admission = false);
    /// the queue and its lock: a batched prompt read scans it for BSTOP/BYIELD lines while it runs
    std::mutex& mu() { return st_->mu; }
    std::deque<std::string>& lines() { return st_->lines; }

    /// the next line, waiting for one; false at the input's end
    bool next(std::string& line);
    /// a line when one waits (the batch slots decode meanwhile)
    bool try_next(std::string& line);
    /// non-blocking check whether a line or EOF is ready (used by ConversationArena to yield immediately)
    bool has_pending() const;
    /// After a YIELD: waits for the server's RESUME; false on STOP or the input's end (the run stops at its next
    /// step).  The image engine's video is the only caller, so the error names it.
    bool resume();

private:
    std::shared_ptr<Shared> st_;
};

}  // namespace strata::core

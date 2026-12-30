#pragma once
// The decisions of --conversation-spill-split that need no GPU (generate.cpp applies them, conversation_spill_test.cpp tests them).

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Whether the draft layer can catch up on a reply's last window: `rows` rows from `pos`; the chain's own step needs a cell
/// past them, which the context's end does not have.
inline bool split_draft_can_finish(int64_t pos, int64_t rows, int64_t max_context) { return pos + rows + 2 <= max_context; }

/// Whether a slot whose reply just ended holds exactly its tokens on every stage and in the draft layer: every row the
/// window committed was emitted (a reply can end inside a window), and the draft layer catches up on them.
inline bool split_slot_whole(int64_t pos, int64_t rows, int64_t kept, int64_t emitted, int64_t max_context, bool drafts) {
    return emitted == kept && (!drafts || split_draft_can_finish(pos, rows, max_context));
}

struct SpillStopResult { size_t saved = 0, unsaved = 0; };

/// A graceful stop's one pass over the conversations the SSD tier may lack: each is tried at most once, and none is started
/// after its time.  The parked ones go first, oldest first, for at most `parked_s`: their RAM comes back, which the
/// snapshots of the newest conversations (`captures`) need; then those, then the parked ones that are left, newest first.
/// `begin_newest` runs before the captures: what is written from there on must not be evicted for an older conversation.
template <class Elapsed, class Parked, class BeginNewest, class Capture>
SpillStopResult spill_stop_pass(size_t parked, size_t captures, double parked_s, double start_s, Elapsed elapsed,
                                Parked write_parked, BeginNewest begin_newest, Capture write_capture) {
    SpillStopResult r;
    auto tally = [&](bool ok) { ++(ok ? r.saved : r.unsaved); };
    size_t next = 0;
    for (; next < parked && elapsed() < parked_s; ++next) tally(write_parked(next));
    begin_newest();
    for (size_t c = 0; c < captures; ++c) tally(elapsed() < start_s && write_capture(c));
    for (size_t i = parked; i-- > next;) tally(elapsed() < start_s && write_parked(i));
    return r;
}

}  // namespace strata::core

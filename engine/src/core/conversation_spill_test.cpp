// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_spill.hpp"
#include "strata/core/split_spill_rules.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }
}  // namespace

int main() {
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    {   // restart sizing through spill_start (the start generate.cpp runs): a persistent tier's own files lower the disk's
        // free space; its next start counts them back, so a tier that filled the disk to its floor keeps every entry, and
        // the 64 MiB minimum is judged with them.  Simulated disk: free space is what the tier's files leave of `disk`.
        auto img = [](int32_t tag) {
            SavedConversation s;
            s.live.ids = {tag, tag + 1};
            s.live.gdn.assign(8 << 20, (uint8_t) tag);
            s.cvec = true;
            return s;
        };
        const fs::path sroot = fs::temp_directory_path() / ("strata-spill-start-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{5, 6};
        constexpr uint64_t MiB = uint64_t(1) << 20, disk = 400 * MiB;
        uint64_t others = 0;   // what other programs take of the disk
        auto on_disk = [&] {
            uint64_t b = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                if (it->is_regular_file(e2)) b += it->file_size(e2);
            return b;
        };
        auto metas = [&] {
            size_t n = 0; std::error_code e2;
            for (auto it = fs::recursive_directory_iterator(sroot, e2); !e2 && it != fs::recursive_directory_iterator(); it.increment(e2))
                n += it->path().extension() == ".meta";
            return n;
        };
        auto avail = [&] { return disk - on_disk() - others; };
        std::string e, why;
        // a first run fills the tier; returns what it kept
        auto fill = [&](int64_t flag, uint64_t floor, int n) {
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            const uint64_t cap = spill_start(s, sroot, avail(), flag, floor, &id, why);
            for (int i = 0; cap && i < n; ++i) s.put(img(10 * (i + 1)), id, e);
            return std::make_pair(cap, s.size());
        };
        auto restart = [&](int64_t flag, uint64_t floor, size_t* adopted, uint64_t* cap) {
            ConversationSpill s;
            size_t cleaned = 0;
            *adopted = 0;
            *cap = spill_start(s, sroot, avail(), flag, floor, &id, why, &cleaned, adopted);
            return s.enabled();
        };
        size_t adopted = 0;
        uint64_t cap = 0;
        {   // fixture D: explicit flag, the reopened cap from free space alone falls under the minimum
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            check(cap1 == 100 * MiB && kept >= 9, "start: explicit flag, first run fills the tier");
            check(spill_start_cap(avail(), 100, 290 * MiB) < kSpillMinCap, "start: from free space alone the restart is under the minimum");
            for (int run = 0; run < 3; ++run)
                check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: D, every restart keeps all and the cap");
            others = 30 * MiB;   // another program takes space: the oldest go, the floor holds
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted < kept && cap < cap1 && on_disk() + others + 290 * MiB <= disk + MiB,
                  "start: space taken by others: the oldest go, the floor holds");
            const size_t left = metas();
            others = 120 * MiB;  // genuinely under the minimum even with the tier's own files: off, nothing removed
            check(!restart(100, 290 * MiB, &adopted, &cap) && cap == 0 && metas() == left && adopted == 0,
                  "start: genuinely full: the tier stays off and keeps its files");
            others = 0;
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == left, "start: space back: the kept files are adopted");
        }
        {   // fixture F: the flag above free - floor, the tier fills to the floor
            const auto [cap1, kept] = fill(1000, 290 * MiB, 16);
            check(cap1 == 110 * MiB && kept >= 10, "start: flag above free space, first run fills to the floor");
            check(restart(1000, 290 * MiB, &adopted, &cap) && adopted == kept && cap == cap1, "start: F, the restart keeps all");
        }
        {   // the automatic size (a quarter of free space), filled to its cap
            const auto [cap1, kept] = fill(-1, 0, 16);
            check(cap1 == 100 * MiB && kept >= 9, "start: default size, first run fills the tier");
            check(spill_start_cap(avail(), -1, 0) < kept * 8 * MiB, "start: from free space alone the default would drop entries");
            check(restart(-1, 0, &adopted, &cap) && adopted == kept && cap + MiB >= cap1, "start: default, the restart keeps all");
        }
        {   // a leftover in the folder is not the tier's: not credited, removed by the start
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) > 0, "start: open to find the folder");
            const fs::path dir = s.dir();
            s.close();
            const uint64_t own = ConversationSpill::retained_bytes(sroot, id);
            { std::ofstream(dir / "conv-999.session.tmp") << std::string(4 << 20, 'x'); }
            check(ConversationSpill::retained_bytes(sroot, id) == own && own > kept * 8 * MiB, "start: a leftover is not counted");
            check(restart(100, 290 * MiB, &adopted, &cap) && adopted == kept && !fs::exists(dir / "conv-999.session.tmp"),
                  "start: the leftover is removed, every entry kept");
            (void) cap1;
        }
        {   // the folder held by another engine: its files are not credited; under the minimum, nothing of it is touched
            const auto [cap1, kept] = fill(100, 290 * MiB, 12);
            const fs::path dir = sroot / spill_detail::persist_name(id.model);
            const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
            check(h != spill_detail::no_lock() && ConversationSpill::retained_bytes(sroot, id) == 0, "start: a held folder counts nothing");
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, &id, why) == 0 && !s.enabled() && metas() == kept,
                  "start: held folder and a full disk: off, its files untouched");
            spill_detail::unlock(h);
            (void) cap1;
        }
        {   // a per-process tier (no persist): sizing as before, from free space alone
            fs::remove_all(sroot, ec);
            others = 0;
            ConversationSpill s;
            check(spill_start(s, sroot, avail(), 100, 290 * MiB, nullptr, why) == 100 * MiB && !s.persistent(), "start: per-process, the flag");
            s.close();
            others = 300 * MiB;
            ConversationSpill t;
            check(spill_start(t, sroot, avail(), 100, 290 * MiB, nullptr, why) == 0 && why == "the disk is full", "start: per-process, full disk: off");
        }
        fs::remove_all(sroot, ec);
    }
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            SavedConversation back;
            {   // a read refused for RAM (limits.admit says no) leaves the entry in place: it reads back once RAM allows
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string e3;
                check(!s.take_serial(m.serial, A, tight, back, e3, &ram_short) && ram_short && back.live.ids.empty(),
                      "RAM refusal: no read, reported as short of RAM");
                check(s.size() == 3 && s.find(m.serial), "RAM refusal: the entry stays");
            }
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix; an entry that is no prefix is never removed for it
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 3 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: entries that are no prefix stay");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            // #11200: an equal-length snapshot is not extended and must keep its persistent SSD copy intact
            check(s.drop_superseded({1, 2, 3}, {}, true).empty() && s.size() == 2 && fs::exists(oldf) && fs::exists(oldm),
                  "drop: an equal-length identical snapshot is kept on SSD (#11200)");
            // put() still deduplicates equal-length snapshots written to SSD directly
            check(s.put(img({50, 51}, 9), A, e2) && s.size() == 2, "put: equal-length SSD write replaces prior SSD copy");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        fs::remove_all(proot, ec);
    }
    {   // --conversation-spill-split: both GPUs' stages of many conversations across restarts
        constexpr int64_t kLayers = 40;
        auto img = [](int32_t tag, int n_ids, int64_t cut) {
            SavedConversation s;
            s.geometry[1] = kLayers;
            auto fill = [&](SavedConversation& x, uint8_t stage) {
                for (int i = 0; i < n_ids; ++i) x.live.ids.push_back(tag + i);
                x.live.gdn.assign(1 << 18, (uint8_t) (tag + stage));
                ConversationCheckpoint c;
                c.ids.assign(x.live.ids.begin(), x.live.ids.begin() + 2);
                c.gdn.assign(1 << 17, (uint8_t) (tag + stage + 1));
                x.checkpoints.push_back(std::move(c));
                ConversationKv kv;
                kv.format = 1; kv.cells = n_ids;
                kv.k.resize(1 << 18);
                kv.k.visit(0, kv.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) ((at + i) * 31 + tag + stage);
                    return true;
                });
                x.kv.push_back(std::move(kv));
            };
            fill(s, 0);
            s.layer_hi = cut;
            SavedConversation part;
            part.geometry = s.geometry;
            fill(part, 100);
            part.layer_lo = cut; part.layer_hi = kLayers;
            s.stage_images.push_back(std::move(part));
            return s;
        };
        auto limits_for = [&](int64_t cut) {
            const SavedConversation s = img(1, 4, cut);
            SessionReadLimits l;
            l.geometry = s.geometry;
            l.layer_range = std::make_pair(int64_t(0), cut);
            l.stage_limits.emplace_back();
            l.stage_limits[0].geometry = s.geometry;
            l.stage_limits[0].layer_range = std::make_pair(cut, kLayers);
            return l;
        };
        auto kv_bytes = [](const SavedConversation& s) {
            std::vector<uint8_t> v;
            s.kv.at(0).k.visit(0, s.kv[0].k.size(), [&](const uint8_t* p, size_t n, size_t) { v.insert(v.end(), p, p + n); return true; });
            return v;
        };
        auto equal = [&](const SavedConversation& a, const SavedConversation& b) {
            if (a.stage_images.size() != 1 || b.stage_images.size() != 1) return false;
            auto one = [&](const SavedConversation& x, const SavedConversation& y) {
                return x.live.ids == y.live.ids && x.live.gdn == y.live.gdn && x.checkpoints.size() == y.checkpoints.size() &&
                       x.checkpoints[0].ids == y.checkpoints[0].ids && x.checkpoints[0].gdn == y.checkpoints[0].gdn &&
                       x.layer_lo == y.layer_lo && x.layer_hi == y.layer_hi && kv_bytes(x) == kv_bytes(y);
            };
            return one(a, b) && one(a.stage_images[0], b.stage_images[0]);
        };
        const fs::path d = fs::temp_directory_path() / ("strata-spill-split-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{71, 72, {"cuda:sm_86", "cuda:sm_86"}}, moved{71, 73, {"cuda:sm_86", "cuda:sm_86"}};
        const uint64_t cap = uint64_t(40) << 20;
        std::string e;
        size_t adopted = 0;
        SessionWriteOptions wo;
        wo.min_free_bytes = 1;
        wo.hold_free_bytes = true;
        auto next = [](int32_t tag, int n) { std::vector<int32_t> v; for (int i = 0; i <= n; ++i) v.push_back(tag + i); return v; };
        {
            ConversationSpill s;
            check(s.open(d, cap, e, nullptr, &id, &adopted), "split: the tier opens");
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& x) -> uint64_t {
                uint64_t serial = 0;
                std::string why;
                return s.put(x, id, why, &serial, wo) ? serial : 0;
            });
            for (int c = 0; c < 8; ++c) w.push(img(1000 * (c + 1), 5, 21));
            w.wait_idle();
            check(s.size() == 8, "split: eight conversations written by the background writer");
        }
        {
            ConversationSpill s;
            check(s.open(d, cap, e, nullptr, &id, &adopted) && adopted == 8, "split: a restart adopts them all");
            bool all = true;
            for (int c = 7; c >= 0; --c) {   // (another order than they were written in)
                const auto m = s.best(next(1000 * (c + 1), 5), {}, true);
                SavedConversation back;
                all = all && m.tokens == 5 && m.live && s.take_serial(m.serial, id, limits_for(21), back, e) &&
                      equal(back, img(1000 * (c + 1), 5, 21));
            }
            check(all && s.size() == 8, "split: every conversation comes back with both stages, byte for byte");
            // a reader with another cut refuses the entry; it is dropped and the prompt is read again
            const auto m = s.best(next(1000, 5), {}, true);
            SavedConversation back;
            check(!s.take_serial(m.serial, id, limits_for(20), back, e) && back.live.ids.empty() && s.size() == 7, "split: another cut is refused");
            // the index of one conversation over the payload of another: valid files, wrong pair
            const auto m2 = s.best(next(2000, 5), {}, true), m3 = s.best(next(3000, 5), {}, true);
            const fs::path f2 = s.find(m2.serial)->file, f3 = s.find(m3.serial)->file;
            fs::copy_file(f3, f2, fs::copy_options::overwrite_existing, ec);
            check(!s.take_serial(m2.serial, id, limits_for(21), back, e) && back.live.ids.empty() && !s.find(m2.serial) &&
                  e.find("index") != std::string::npos, "split: a payload its index does not describe is refused");
            // a damaged second stage
            const auto m4 = s.best(next(4000, 5), {}, true);
            const fs::path f4 = s.find(m4.serial)->file;
            { std::fstream io(f4, std::ios::in | std::ios::out | std::ios::binary); io.seekp((std::streamoff) (fs::file_size(f4) - 1000)); io.put('\x7f'); }
            check(!s.take_serial(m4.serial, id, limits_for(21), back, e) && !s.find(m4.serial), "split: a damaged second stage is refused");
            // a read refused for RAM keeps the entry
            auto tight = limits_for(21);
            tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
            bool ram_short = false;
            check(!s.take_serial(m3.serial, id, tight, back, e, &ram_short) && ram_short && s.find(m3.serial), "split: RAM refusal keeps the entry");
            // the reserve: nothing is written, nothing is left, and the older copy of the conversation stays
            const size_t before = s.size();
            auto full = wo;
            full.fault = [](const char* step) { return std::string(step) == "reserve" ? ENOSPC : 0; };
            check(!s.put(img(3000, 9, 21), id, e, nullptr, full) && s.size() == before && s.find(m3.serial) && s.budget().reserved == 0,
                  "split: the disk reserve refuses the write and the older copy stays");
            check(s.put(img(3000, 9, 21), id, e, nullptr, wo) && s.size() == before && !s.find(m3.serial), "split: the grown one replaces it once written");
            // a stage missing from the image is never written
            SavedConversation half = img(9000, 5, 21);
            half.stage_images[0].kv.clear();
            half.stage_images[0].layer_hi = 30;
            check(!s.put(half, id, e, nullptr, wo) && s.size() == before, "split: an incomplete image is refused");
            uint64_t on_disk = 0;
            for (const auto& f : fs::directory_iterator(s.dir())) {
                on_disk += fs::file_size(f.path(), ec);
                check(f.path().extension() == ".session" || f.path().extension() == ".meta" || f.path().filename() == ".lock", "split: no temporary left");
            }
            check(on_disk <= cap, "split: the folder stays under the cap");
        }
        {   // the least recently used goes at a small cap
            ConversationSpill s;
            check(s.open(d, uint64_t(7) << 20, e, nullptr, &id, &adopted), "split: a smaller cap");
            for (int c = 20; c < 30; ++c) check(s.put(img(1000 * c, 5, 21), id, e, nullptr, wo) && s.bytes() <= s.budget().cap, "split: LRU under the cap");
            check(s.best(next(29000, 5), {}, true).tokens == 5 && s.best(next(20000, 5), {}, true).tokens == 0, "split: the oldest went");
        }
        fs::remove_all(d, ec);
        {   // STRATA_SPILL_READ_ASYNC: a read on a thread of its own
            struct Gate {   // holds the reader where a test puts it
                std::mutex mu;
                std::condition_variable cv;
                bool in = false, open = false;
                void pass() {
                    std::unique_lock<std::mutex> lk(mu);
                    in = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return open; });
                }
                void wait_in() { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return in; }); }
                void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            };
            auto held_at = [&](Gate& gate) {   // stops after the file is open and its header checked
                auto l = limits_for(21);
                l.admit = [&gate](uint64_t, std::string&) { gate.pass(); return true; };
                return l;
            };
            auto files_of = [&](const ConversationSpill& s, uint64_t serial) {
                const auto en = s.find(serial);
                return en && fs::exists(en->file) && fs::exists(fs::path(en->file).replace_extension(".meta"));
            };
            const uint64_t big_cap = uint64_t(200) << 20;
            const auto none = std::vector<ConversationImageKey>{};
            uint64_t big_serial = 0;
            {
                ConversationSpill s;
                check(s.open(d, big_cap, e, nullptr, &id, &adopted), "beside: opens");
                check(s.put(img(1000, 5, 21), id, e, nullptr, wo) && s.put(img(2000, 5, 21), id, e, nullptr, wo), "beside: two written");
                const auto m = s.best(next(1000, 5), none, true);
                {   // slow disk: the caller goes on, uses the tier, and gets the whole image at the end
                    Gate gate;
                    std::atomic<int> woke{0};
                    std::atomic<bool> done_first{false};
                    std::optional<SpillReader> r;
                    r.emplace(s, m.serial, SessionFileIdentity(id), held_at(gate), std::function<void()>{},
                              [&] { done_first = r->done(); ++woke; });
                    gate.wait_in();
                    int windows = 0;
                    for (; windows < 100; ++windows) check(!r->done() && s.best(next(2000, 5), none, true).tokens == 5, "beside: windows run while it reads");
                    check(s.put(img(5000, 5, 21), id, e, nullptr, wo), "beside: the tier takes a write meanwhile");
                    gate.release();
                    auto& got = r->join();
                    check(windows == 100 && got.ok && !got.cancelled && !got.ram_short && woke == 1 && done_first && r->bytes_read() > 0 && got.ms > 0,
                          "beside: it ends once, done before the caller is woken");
                    check(equal(got.image, img(1000, 5, 21)) && files_of(s, m.serial), "beside: the image is whole and the entry stays");
                    check(spill_read_current(s, m, got.image, next(1000, 5), none, true), "beside: it serves the prompt that asked");
                    // another conversation, prefix length, steering or picture
                    auto shorter = m;
                    shorter.tokens = 2;
                    check(!spill_read_current(s, m, got.image, next(2000, 5), none, true) &&
                          !spill_read_current(s, shorter, got.image, next(1000, 5), none, true) &&
                          !spill_read_current(s, m, got.image, next(1000, 5), none, false) &&
                          !spill_read_current(s, m, got.image, next(1000, 5), {ConversationImageKey{1, 9}}, true),
                          "beside: it serves no other prompt, prefix, steering or picture");
#ifdef STRATA_WITH_LOOP
                    check(!spill_read_current(s, m, got.image, next(1000, 5), none, true, 3), "beside: nor another loop mode");
#endif
                }
                {   // given up before the first block, and by the destructor
                    Gate gate;
                    SpillReader r(s, m.serial, id, limits_for(21), [&] { gate.pass(); });
                    gate.wait_in();
                    r.cancel();
                    gate.release();
                    check(!r.join().ok && r.join().cancelled && !r.join().ram_short && r.join().image.live.ids.empty() && files_of(s, m.serial),
                          "beside: given up, nothing handed out, the entry and its files stay");
                    { SpillReader gone(s, m.serial, id, limits_for(21)); }
                    check(files_of(s, m.serial), "beside: left without a join, the entry stays");
                }
                {   // given up inside a file of several blocks
                    auto big = img(7000, 5, 21);
                    big.live.gdn.assign(40 << 20, 7);
                    check(s.put(big, id, e, &big_serial, wo), "beside: a file of several blocks");
                    Gate gate;
                    SpillReader r(s, big_serial, id, held_at(gate));
                    gate.wait_in();
                    const uint64_t at = r.bytes_read();
                    r.cancel();
                    gate.release();
                    check(!r.join().ok && r.join().cancelled && r.bytes_read() == at && at > 0 && files_of(s, big_serial),
                          "beside: given up at the next block, the entry stays");
                }
                {   // no RAM, by the preflight and by an allocation that throws on the thread
                    auto tight = limits_for(21);
                    tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                    SpillReader r(s, m.serial, id, tight);
                    check(!r.join().ok && r.join().ram_short && !r.join().cancelled && files_of(s, m.serial), "beside: a RAM refusal keeps the entry");
                    SpillReader t(s, m.serial, id, limits_for(21), [] { throw std::bad_alloc(); });
                    check(!t.join().ok && t.join().ram_short && t.done() && files_of(s, m.serial), "beside: a failed allocation keeps the entry");
                }
                {   // replaced by the grown conversation while it is read: the old image is not used
                    Gate gate;
                    SpillReader r(s, m.serial, id, held_at(gate));
                    gate.wait_in();
                    check(s.put(img(1000, 9, 21), id, e, nullptr, wo) && !s.find(m.serial), "beside: replaced meanwhile");
                    gate.release();
                    const auto& got = r.join();
                    check(!spill_read_current(s, m, got.image, next(1000, 5), none, true) && s.best(next(1000, 9), none, true).tokens == 9,
                          "beside: a replaced entry's image is not used, the newer one stays");
                }
                {   // gone before the read starts
                    const auto m5 = s.best(next(5000, 5), none, true);
                    Gate gate;
                    SpillReader r(s, m5.serial, id, limits_for(21), [&] { gate.pass(); });
                    gate.wait_in();
                    check(s.drop_serial(m5.serial), "beside: dropped meanwhile");
                    gate.release();
                    check(!r.join().ok && !r.join().cancelled && !r.join().ram_short, "beside: a dropped entry is not read");
                }
                {   // damaged, and of another configuration: refused and dropped, as by a read on the caller's thread
                    const auto m2 = s.best(next(2000, 5), none, true);
                    const fs::path f2 = s.find(m2.serial)->file;
                    { std::fstream io(f2, std::ios::in | std::ios::out | std::ios::binary); io.seekp((std::streamoff) (fs::file_size(f2) - 1000)); io.put('\x7f'); }
                    SpillReader r(s, m2.serial, id, limits_for(21));
                    check(!r.join().ok && !r.join().cancelled && !r.join().ram_short && r.join().image.live.ids.empty() && !s.find(m2.serial) &&
                          !fs::exists(f2), "beside: a damaged file is refused and dropped");
                    uint64_t other = 0;
                    check(s.put(img(6000, 5, 21), id, e, &other, wo), "beside: one more");
                    SpillReader q(s, other, moved, limits_for(21));
                    check(!q.join().ok && !s.find(other), "beside: another configuration is refused");
                }
                {   // a stop while it reads
                    SpillReader r(s, big_serial, id, limits_for(21));
                    r.cancel();
                    (void) r.join();
                    s.close();
                }
            }
            {
                ConversationSpill s;
                check(s.open(d, big_cap, e, nullptr, &id, &adopted) && adopted == 2, "beside: a restart finds what was being read");
                const auto m = s.best(next(7000, 5), none, true);
                SpillReader r(s, m.serial, id, limits_for(21));
                check(r.join().ok && r.join().image.live.gdn == std::vector<uint8_t>(40 << 20, 7), "beside: and reads it back");
            }
            fs::remove_all(d, ec);
        }
        {
            ConversationSpill s;
            check(s.open(d, cap, e, nullptr, &id, &adopted) && s.put(img(1000, 5, 21), id, e, nullptr, wo), "split: one entry of this layout");
        }
        {   // another split (its layer ends are in the configuration) adopts nothing
            ConversationSpill s;
            check(s.open(d, cap, e, nullptr, &moved, &adopted) && adopted == 0 && s.size() == 0, "split: another layout adopts nothing");
        }
        fs::remove_all(d, ec);
        {   // room: an older copy stays until its successor is published, others go only when that is enough
            constexpr uint64_t MiB = uint64_t(1) << 20;
            ConversationSpill s;
            check(s.open(d, 8 * MiB, e, nullptr, &id, &adopted), "room: opens");
            auto disk = wo;   // a disk of our own: `disk_free` bytes free, the reserve `floor`
            uint64_t disk_free = 1000 * MiB;
            disk.free_bytes = [&] { return disk_free; };
            disk.min_free_bytes = 50 * MiB;
            auto has = [&](int32_t tag, int n) { return s.best(next(tag, n), {}, true).tokens == n; };
            for (int32_t tag : {1000, 2000, 3000}) check(s.put(img(tag, 5, 21), id, e, nullptr, disk), "room: three written");
            const uint64_t need = (uint64_t) img(1000, 5, 21).bytes() + MiB;
            // an index file is counted, and the estimate is no less than the file
            {
                const auto en = s.entry(0);
                const uint64_t meta = fs::file_size(fs::path(en.file).replace_extension(".meta"), ec);
                const SavedConversation i5 = img(1000, 5, 21);
                const uint64_t est = ConversationSpill::index_bytes(i5.live.ids, i5.live.imgs, i5.checkpoints);
                check(est >= meta && est < meta + 8192 && ConversationSpill::put_ram_bytes(est) >= 16 * MiB + 2 * est, "room: the index is counted");
            }
            const uint64_t t0 = s.clock();
            // the disk is short by more than everything the tier could give: nothing goes
            disk_free = 50 * MiB;
            disk.min_free_bytes = 200 * MiB;
            check(!s.put(img(4000, 5, 21), id, e, nullptr, disk) && s.size() == 3 && e.find("no room") != std::string::npos, "room: hopeless, nothing evicted");
            // short by one entry: the least recently used goes, no more
            disk.min_free_bytes = 50 * MiB;
            disk_free = 50 * MiB + need;
            check(s.put(img(4000, 5, 21), id, e, nullptr, disk) && s.size() == 3 && !has(1000, 5) && has(2000, 5) && has(3000, 5), "room: one goes for the reserve");
            // a write that fails after its room was made leaves the older copy of its conversation
            disk_free = 1000 * MiB;
            auto broken = disk;
            broken.fault = [](const char* step) { return std::string(step) == "file_flush" ? EIO : 0; };
            check(!s.put(img(2000, 9, 21), id, e, nullptr, broken) && has(2000, 5) && s.budget().reserved == 0, "room: a failed successor, the older stays");
            // ... also when only that older copy could give the room: it is not given up for an unwritten file
            while (s.size() > 1) for (size_t i = 0; i < s.size(); ++i) if (s.entry(i).live.ids[0] != 2000) { s.drop(i); break; }
            disk_free = 50 * MiB + need / 2;
            check(!s.put(img(2000, 9, 21), id, e, nullptr, disk) && has(2000, 5) && e.find("older copy") != std::string::npos, "room: the older copy is no victim");
            disk_free = 1000 * MiB;
            check(s.put(img(2000, 9, 21), id, e, nullptr, disk) && s.size() == 1 && s.best(next(2000, 9), {}, true).tokens == 9, "room: published, then the older goes");
            // a write given up at its deadline: nothing published, the older copy stays
            auto late = disk;
            int asked = 0;
            late.cancel = [&] { return ++asked >= 1; };
            check(!s.put(img(2000, 12, 21), id, e, nullptr, late) && asked == 1 && s.best(next(2000, 12), {}, true).tokens == 9 && s.size() == 1, "cancel: the older copy stays");
            // a pass never evicts what it wrote: five fit under the cap, the sixth is refused and the five stay
            check(s.clock() > t0, "clock: runs");
            while (s.size() > 0) s.drop(0);
            check(s.put(img(5000, 5, 21), id, e, nullptr, disk), "pass: an old one");
            const uint64_t pass = s.clock();
            int wrote = 0;
            for (int32_t tag : {6000, 7000, 8000, 9000, 10000, 11000}) wrote += s.put(img(tag, 5, 21), id, e, nullptr, disk, pass) ? 1 : 0;
            check(wrote == 5 && has(6000, 5) && has(7000, 5) && has(8000, 5) && has(9000, 5) && has(10000, 5) && !has(5000, 5) && !has(11000, 5), "pass: no rewrite circle");
            const auto h = img(6000, 5, 21);
            check(s.holds(h.live.ids, {}, true) && s.holds({6000, 6001}, {}, true) && !s.holds(h.live.ids, {}, false) && !s.holds(next(6000, 5), {}, true),
                  "holds: the tokens or a continuation, same steering");
            check(!s.put(img(1, 5, 21), id, e, nullptr, disk, 0) && s.size() == 5, "pass: everything protected, nothing goes");
            SavedConversation big = img(1, 5, 21);
            big.live.gdn.resize(9 << 20);
            check(!s.put(big, id, e, nullptr, disk) && s.size() == 5, "room: larger than the tier, nothing goes");
        }
        fs::remove_all(d, ec);
    }
    {   // the rules of a slot's end and of the stop
        check(split_slot_whole(100, 5, 3, 3, 1000, true), "slot: every committed row emitted");
        check(!split_slot_whole(100, 5, 3, 2, 1000, true), "slot: a reply that ends inside its window is not whole");
        check(split_slot_whole(993, 5, 5, 5, 1000, true) && !split_slot_whole(994, 5, 5, 5, 1000, true) && split_slot_whole(994, 5, 5, 5, 1000, false),
              "slot: at the context's end the draft layer cannot finish");
        double t = 0;
        std::vector<std::string> log;
        auto run = [&](size_t parked, size_t fresh, double each) {
            t = 0;
            log.clear();
            return spill_stop_pass(parked, fresh, 5.0, 12.0, [&] { return t; },
                                   [&](size_t i) { log.push_back("p" + std::to_string(i)); t += each; return i != 1; },
                                   [&] { log.push_back("|"); },
                                   [&](size_t i) { log.push_back("c" + std::to_string(i)); t += each; return true; });
        };
        auto r = run(3, 5, 0.1);
        check(log == std::vector<std::string>({"p0", "p1", "p2", "|", "c0", "c1", "c2", "c3", "c4"}) && r.saved == 7 && r.unsaved == 1, "stop: each once");
        r = run(4, 2, 3.0);   // slow: two parked, the newest, then the time is over
        check(log == std::vector<std::string>({"p0", "p1", "|", "c0", "c1"}) && r.saved == 3 && r.unsaved == 3, "stop: the newest before the rest, the others counted");
        r = run(4, 1, 2.6);
        check(log == std::vector<std::string>({"p0", "p1", "|", "c0", "p3", "p2"}) && r.saved == 4 && r.unsaved == 1, "stop: what time is left, newest first");
        r = run(0, 0, 1.0);
        check(r.saved == 0 && r.unsaved == 0, "stop: nothing to do");
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    {   // an agent conversation (its reply re-rendered by the client): the parked newer snapshot deletes the spilled older one
        auto agent = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 3);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); c.gdn.assign(4096, 4); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::vector<int32_t> root, body, old_tail, new_tail;
        for (int32_t i = 1; i <= 40; ++i) root.push_back(i);
        for (int32_t i = 100; i < 180; ++i) body.push_back(i);
        for (int32_t i = 500; i < 520; ++i) old_tail.push_back(i);
        for (int32_t i = 600; i < 630; ++i) new_tail.push_back(i);
        auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const auto mid = join(root, std::vector<int32_t>(body.begin(), body.begin() + 40));
        const fs::path d = fs::temp_directory_path() / ("strata-spill-agent-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{31, 41};
        std::string er;
        ConversationSpill sp;
        check(sp.open(d, uint64_t(64) << 20, er), "agent: the tier opens");
        const auto older = join(join(root, body), old_tail);
        check(sp.put(agent(older, {root, mid, join(join(root, body), std::vector<int32_t>(old_tail.begin(), old_tail.begin() + 10))}), id, er) &&
              sp.size() == 1, "agent: the older snapshot is spilled");
        const auto next = join(join(join(root, body), new_tail), std::vector<int32_t>{700, 701});
        const ConversationCheckpoint kroot = [&] { ConversationCheckpoint c; c.ids = root; return c; }();
        const ConversationCheckpoint kmid = [&] { ConversationCheckpoint c; c.ids = mid; return c; }();
#ifdef STRATA_WITH_LOOP
#define SPILL_CHAIN(...) 0, __VA_ARGS__
#else
#define SPILL_CHAIN(...) __VA_ARGS__
#endif
        check(sp.drop_superseded(next, {}, true).empty() && sp.size() == 1, "agent: without the chain nothing is known");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot})).empty() && sp.size() == 1, "agent: a chain without the checkpoint keeps it");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: the chain holds the deepest checkpoint the new prompt extends: deleted");
        // non-persistent scratch tier: equal-length identical snapshot is still dropped to reclaim SSD space
        check(sp.put(agent(older, {root, mid}), id, er) && sp.size() == 1, "agent: re-spill on non-persistent tier");
        check(sp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: non-persistent tier drops equal-length copy when parked in RAM");
        // #11200: persistent tier keeps an equal-length identical snapshot (even with checkpoints),
        // while still dropping an equal-length rewritten-tail snapshot whose final IDs changed
        {
            const fs::path dp = fs::temp_directory_path() / ("strata-spill-agent-persist-" + std::to_string(std::random_device{}()));
            size_t adp = 0;
            ConversationSpill spp;
            check(spp.open(dp, uint64_t(64) << 20, er, nullptr, &id, &adp), "agent-persist: tier opens");
            check(spp.put(agent(older, {root, mid}), id, er) && spp.size() == 1, "agent-persist: spilled");
            check(spp.drop_superseded(older, {}, true, SPILL_CHAIN({kroot, kmid})).empty() && spp.size() == 1,
                  "agent-persist: equal-length identical snapshot with checkpoints is kept (#11200)");
            auto same_len_rewritten = older;
            for (size_t k = same_len_rewritten.size() - old_tail.size(); k < same_len_rewritten.size(); ++k)
                same_len_rewritten[k] += 1000;
            check(same_len_rewritten.size() == older.size() &&
                  spp.drop_superseded(same_len_rewritten, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) &&
                  spp.size() == 0,
                  "agent-persist: equal-length rewritten-tail snapshot is still dropped (#11200)");
            spp.close();
            std::error_code ecp;
            fs::remove_all(dp, ecp);
        }
        std::error_code ec2;
        fs::remove_all(d, ec2);
    }
    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.drop_superseded({30, 31, 32}, {}, true).empty(), "drop_superseded on an empty tier returns empty");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (400 ms against about 1.25 x 380 ms)");
        check(c.worth(8000, 350000000), "an 8K one is (1600 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: the same 2K conversation is worth spilling
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(slow.worth(2000, 264000000), "on a slower card a 2K conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s), "wait_idle_until returns true once drained");
            check(third_in.load() && w.idle(), "the queue drains");
            auto done = w.take_done();
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        {   // #9664: wait_done returns once one image is written, not when the writer is idle
            Gate g3, g4;
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { (v == 1 ? g3 : g4).enter(); return 1; });
            check(!w.wait_done(), "wait_done on an idle writer with nothing written: false at once");
            w.push(1);
            g3.wait_entered(1);
            w.push(2);
            std::atomic<bool> got{false};
            std::thread t([&] { got = w.wait_done(); });
            std::this_thread::sleep_for(100ms);
            check(!got.load(), "wait_done waits while the first is being written");
            g3.release();
            g4.wait_entered(1);   // the first is done, the second is in flight
            t.join();
            check(got.load() && !w.idle() && w.take_done().size() == 1, "wait_done returns with the first written, the second in flight");
            g4.release();
            check(w.wait_done() && w.take_done().size() == 1, "and again for the second");
            check(!w.wait_done(), "then nothing is left to wait for");
        }
        {   // wait_idle_until returns false when a write is still active past the deadline, then true after release
            Gate g5;
            BackgroundWriter<int> w([&](const int&) -> uint64_t { g5.enter(); return 1; });
            w.push(42);
            g5.wait_entered(1);
            check(!w.wait_idle_until(std::chrono::steady_clock::now() + 50ms), "wait_idle_until times out while busy");
            g5.release();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s) && w.idle(), "wait_idle_until succeeds once idle");
        }
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        sp.close();
    }
    {   // #11116: SSD spill write and read forward SessionWriteOptions / SessionReadLimits progress and phase callbacks
        SavedConversation big;
        big.live.ids = {10, 20, 30, 40};
        big.live.gdn.assign(1 << 20, 0x5a);
        big.cvec = true;
        const SessionFileIdentity id{77, 88};
        ConversationSpill sp;
        std::string perr;
        check(sp.open(root, uint64_t(64) << 20, perr), "progress: open tier");
        int w_prog = 0, w_phase = 0, r_prog = 0;
        uint64_t w_last_done = 0, r_last_done = 0;
        SessionWriteOptions wopts;
        wopts.progress = [&](uint64_t done, uint64_t) { ++w_prog; w_last_done = done; };
        wopts.phase = [&](const char*, uint64_t) { ++w_phase; };
        uint64_t serial = 0;
        check(sp.put(big, id, perr, &serial, wopts) && serial != 0, "progress: put succeeds");
        check(w_prog >= 2 && w_last_done >= (1u << 20), "progress: put fires progress callbacks");
        check(w_phase >= 1, "progress: put fires phase callbacks (flush/publish)");
        SessionReadLimits rlim;
        rlim.progress = [&](uint64_t done, uint64_t) { ++r_prog; r_last_done = done; };
        SavedConversation back;
        check(sp.take_serial(serial, id, rlim, back, perr) && back.live.gdn == big.live.gdn, "progress: take_serial succeeds");
        check(r_prog >= 1 && r_last_done >= (1u << 20), "progress: take_serial fires progress callbacks");
        sp.close();
    }
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

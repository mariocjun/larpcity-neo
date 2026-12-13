#include "larp/shader/structure.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <string_view>

#include "larp/shader/rule_trace.h"

namespace larp::shader::structure {

using gfx10::Fields;
using gfx10::Operand;
using ir::Exit;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
namespace gf = gfx10::fields;

namespace detail {
thread_local bool live_quads = true;
thread_local std::optional<bool> safe_restrict;

void PairMemo::reset() noexcept {
  used_ = 0;
  if (++epoch_ == 0) {
    for (Slot& s : slots_) s.epoch = 0;
    epoch_ = 1;
  }
}

usize PairMemo::index(u32 f, u32 c) const noexcept {
  u64 h = 0;
  for (const u64 n : {u64{f}, u64{c}}) h = (((h << 5) | (h >> 59)) ^ n) * 0x517c'c1b7'2722'0a95ull;
  const usize mask = slots_.size() - 1;
  usize i = static_cast<usize>(h ^ (h >> 32)) & mask;
  for (;;) {
    const Slot& s = slots_[i];
    if (s.epoch != epoch_ || (s.f == f && s.c == c)) return i;
    i = (i + 1) & mask;
  }
}

std::optional<Bool> PairMemo::find(u32 f, u32 c) const noexcept {
  if (slots_.empty()) return std::nullopt;
  const Slot& s = slots_[index(f, c)];
  if (s.epoch != epoch_) return std::nullopt;
  return s.result;
}

void PairMemo::insert(u32 f, u32 c, Bool result) {
  if (slots_.empty() || used_ * 3 >= slots_.size() * 2) {
    std::vector<Slot> old(slots_.empty() ? 64 : slots_.size() * 2);
    slots_.swap(old);
    used_ = 0;
    for (const Slot& s : old) {
      if (s.epoch != epoch_) continue;
      slots_[index(s.f, s.c)] = s;
      ++used_;
    }
  }
  Slot& dest = slots_[index(f, c)];
  if (dest.epoch != epoch_) ++used_;
  dest = {f, c, result, epoch_};
}

usize BoolTable::index(u32 a, u32 b, u32 c) const noexcept {
  u64 h = 0;
  for (const u64 n : {u64{a}, u64{b}, u64{c}}) h = (((h << 5) | (h >> 59)) ^ n) * 0x517c'c1b7'2722'0a95ull;
  const usize mask = slots_.size() - 1;
  usize i = static_cast<usize>(h ^ (h >> 32)) & mask;
  for (;;) {
    const Slot& s = slots_[i];
    if (s.result.id == kEmpty || (s.a == a && s.b == b && s.c == c)) return i;
    i = (i + 1) & mask;
  }
}

std::optional<Bool> BoolTable::find(u32 a, u32 b, u32 c) const noexcept {
  if (slots_.empty()) return std::nullopt;
  const Bool r = slots_[index(a, b, c)].result;
  if (r.id == kEmpty) return std::nullopt;
  return r;
}

void BoolTable::insert(u32 a, u32 b, u32 c, Bool result) {
  if (slots_.empty() || used_ * 3 >= slots_.size() * 2) {
    std::vector<Slot> old(slots_.empty() ? 32 : slots_.size() * 2);
    slots_.swap(old);
    used_ = 0;
    for (const Slot& s : old) {
      if (s.result.id == kEmpty) continue;
      slots_[index(s.a, s.b, s.c)] = s;
      ++used_;
    }
  }
  Slot& dest = slots_[index(a, b, c)];
  if (dest.result.id == kEmpty) ++used_;
  dest = {a, b, c, result};
}

void IteCache::insert(u32 f, u32 g, u32 h, Bool r) {
  // (the table grows, keeping its results, while it is an eighth full, up to its cap: a larger one forgets less)
  ++stored_;
  if (stored_ * 8 > slots_.size() && slots_.size() < kMax) {
    std::vector<Slot> old(std::min(slots_.size() * 4, kMax), Slot{kEmpty, kEmpty, kEmpty, kEmpty});
    slots_.swap(old);
    for (const Slot& e : old) {
      if (e.f != kEmpty) slots_[slot(e.f, e.g, e.h, slots_.size())] = e;
    }
    stored_ = 0;
  }
  slots_[slot(f, g, h, slots_.size())] = Slot{f, g, h, r.id};
}

usize HashAtom::operator()(const Atom& a) const noexcept {
  u64 h = 0;
  for (const u64 n : {u64{a.kind}, u64{a.value.id}, u64{a.high.id}, a.constant})
    h = (((h << 5) | (h >> 59)) ^ n) * 0x517c'c1b7'2722'0a95ull;
  return static_cast<usize>(h ^ (h >> 32));
}
}  // namespace detail

bool safe_restrict_enabled() {
  static const bool env_on = [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* v = std::getenv("LARP_SAFE_BDD_RESTRICT");
    if (!v) return false;
    std::string_view s(v);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
      s.remove_suffix(1);
    return s == "1";
  }();
  return detail::safe_restrict.value_or(env_on);
}

namespace {
constexpr usize kMaxNodes = usize{1} << 21;
// Case splits Bools::meet makes before it gives up.
constexpr usize kMaxMeet = usize{1} << 16;
// Conditions Meets keeps; past that, they are searched anew.
constexpr usize kMaxMeets = usize{1} << 18;
constexpr usize kMaxRounds = 256;
constexpr usize kNever = static_cast<usize>(-1);

constexpr ShaderError kTooLarge = ShaderError::isa(0, "lane conditions too large");

// The order in which the Rust's `masks` table (a hashbrown map of Key with
// the FxHash step as its hash) yields its keys: by bucket. The order decides
// which low dword Structured::highs keeps for a high dword two masks share,
// so the table's buckets are kept here as hashbrown fills them: groups of 16
// probed in triangular steps from the hash's low bits, grown when full (a
// table is cleared, never deleted from, before its last insert).
class MaskOrder {
 public:
  void insert(const Key& k) {
    // (the Rust reserves room for one more before it looks the key up)
    if (growth_left_ == 0) grow();
    if (!known_.insert(k).second) return;
    buckets_[free_bucket(hash(k))] = k;
    --growth_left_;
  }
  void clear() {
    if (known_.empty()) return;
    known_.clear();
    std::ranges::fill(buckets_, std::nullopt);
    growth_left_ = capacity(buckets_.size());
  }
  [[nodiscard]] const std::vector<std::optional<Key>>& buckets() const noexcept { return buckets_; }

 private:
  static constexpr usize kGroup = 16;

  static u64 hash(const Key& k) noexcept {
    u64 h = 0;
    for (const u64 n : {u64{k.first.id}, u64{k.second.id}}) h = (((h << 5) | (h >> 59)) ^ n) * 0x517c'c1b7'2722'0a95ull;
    // (the release's `Fx::finish`: the high bits, which the multiplications mix best, come down)
    return std::rotl(h, 26);
  }
  static usize capacity(usize buckets) noexcept {
    if (buckets == 0) return 0;
    return buckets <= 8 ? buckets - 1 : buckets / 8 * 7;
  }
  static usize buckets_for(usize items) noexcept {
    if (items < 4) return 4;
    if (items < 8) return 8;
    if (items < 15) return 16;
    return std::bit_ceil(items * 8 / 7);
  }
  // The first empty bucket on the probe sequence of `h`.
  [[nodiscard]] usize free_bucket(u64 h) const noexcept {
    const usize n = buckets_.size();
    const usize mask = n - 1;
    usize pos = static_cast<usize>(h) & mask;
    for (usize stride = 0;;) {
      for (usize i = 0; i < kGroup; ++i) {
        const usize at = pos + i;
        // A table smaller than a group has empty control bytes after its
        // last bucket; one of them sends the insert to the first free bucket.
        if (n < kGroup && at >= n) {
          if (at >= kGroup && buckets_[at - kGroup]) continue;
          if (!buckets_[at & mask]) return at & mask;
          for (usize x = 0; x < n; ++x)
            if (!buckets_[x]) return x;
        } else if (!buckets_[at & mask]) {
          return at & mask;
        }
      }
      stride += kGroup;
      pos = (pos + stride) & mask;
    }
  }
  void grow() {
    const usize full = capacity(buckets_.size());
    const std::vector<std::optional<Key>> old = std::move(buckets_);
    buckets_.assign(buckets_for(std::max(known_.size() + 1, full + 1)), std::nullopt);
    for (const auto& k : old)
      if (k) buckets_[free_bucket(hash(*k))] = k;
    growth_left_ = capacity(buckets_.size()) - known_.size();
  }

  std::vector<std::optional<Key>> buckets_;
  std::set<Key> known_;
  usize growth_left_ = 0;
};

std::optional<std::string_view> strip_prefix(std::string_view s, std::string_view p) {
  if (!s.starts_with(p)) return std::nullopt;
  return s.substr(p.size());
}
std::optional<std::string_view> strip_suffix(std::string_view s, std::string_view p) {
  if (!s.ends_with(p)) return std::nullopt;
  return s.substr(0, s.size() - p.size());
}
}  // namespace

std::vector<Value> Atom::values() const {
  switch (kind) {
    case Opaque:
      if (high != value) return {value, high};
      return {value};
    case Constant:
      return {};
    default:
      return {value};
  }
}

// ---- Bools ------------------------------------------------------------------

Bools::Bools() : nodes_{Node{kTerminal, kFalse, kFalse}, Node{kTerminal, kTrue, kTrue}} {}

Bools Bools::reversed() const {
  Bools b;
  b.atoms_.assign(atoms_.rbegin(), atoms_.rend());
  b.born_.assign(born_.rbegin(), born_.rend());
  for (usize v = 0; v < b.atoms_.size(); ++v) b.ids_[b.atoms_[v]] = static_cast<u32>(v);
  return b;
}

Bool Bools::import_node(const Bools& other, Bool x, detail::BoolMap& memo) {
  if (x == kTrue || x == kFalse) return x;
  if (const auto it = memo.find(x.id); it != memo.end()) return it->second;
  const auto [v, lo0, hi0] = other.nodes_[x.id];
  const Bool lo = import_node(other, lo0, memo);
  const Bool hi = import_node(other, hi0, memo);
  const auto id = ids_.find(other.atoms_[v]);
  if (id == ids_.end()) {
    // (not a table this one was made for: the Rust panics)
    overflow_ = true;
    return kFalse;
  }
  const Bool var = mk(id->second, kFalse, kTrue);
  const Bool r = ite(var, hi, lo);
  memo[x.id] = r;
  return r;
}

std::optional<std::tuple<Atom, Bool, Bool>> Bools::node(Bool b) const {
  if (b.id >= nodes_.size()) return std::nullopt;
  const auto [v, lo, hi] = nodes_[b.id];
  if (v == kTerminal) return std::nullopt;
  return std::tuple{atoms_[v], lo, hi};
}

std::vector<Atom> Bools::support(Bool b) const {
  std::vector<u32> vs = vars(b);
  std::ranges::sort(vs);
  std::vector<Atom> out;
  out.reserve(vs.size());
  for (const u32 v : vs) out.push_back(atoms_[v]);
  return out;
}

std::vector<u32> Bools::vars(Bool b) const {
  std::vector<Bool> seen;
  std::vector<u32> vars;
  std::vector<Bool> stack{b};
  while (!stack.empty()) {
    const Bool x = stack.back();
    stack.pop_back();
    const auto [v, lo, hi] = nodes_[x.id];
    if (v == kTerminal || std::ranges::find(seen, x) != seen.end()) continue;
    seen.push_back(x);
    if (std::ranges::find(vars, v) == vars.end()) vars.push_back(v);
    stack.push_back(lo);
    stack.push_back(hi);
  }
  return vars;
}

Bool Bools::atom(const Atom& atom, usize born) {
  auto it = ids_.find(atom);
  if (it == ids_.end()) {
    atoms_.push_back(atom);
    born_.push_back(born);
    it = ids_.emplace(atom, static_cast<u32>(atoms_.size() - 1)).first;
  }
  return mk(it->second, kFalse, kTrue);
}

namespace {
constexpr u32 kNodeBits = 21;  // kMaxNodes = 1 << 21
static_assert(kMaxNodes == usize{1} << kNodeBits);
// The hash of a node for unique_: its low bits pick the first slot, its top bits go into the slot.
inline u64 unique_hash(u32 v, u32 lo, u32 hi) noexcept {
  // (node numbers fit in kNodeBits; a variable past the bits left only shares a hash)
  u64 k = u64{lo} | u64{hi} << kNodeBits | u64{v} << (2 * kNodeBits);
  // MurmurHash3's finalizer: every bit of the key moves every bit of the hash.
  k = (k ^ (k >> 33)) * 0xFF51'AFD7'ED55'8CCDull;
  k = (k ^ (k >> 33)) * 0xC4CE'B9FE'1A85'EC53ull;
  return k ^ (k >> 33);
}
inline u32 unique_slot(u64 h, u32 b) noexcept { return static_cast<u32>(h >> (32 + kNodeBits)) << kNodeBits | b; }
}  // namespace

void Bools::remake_unique(usize slots) {
  unique_.assign(slots, 0);
  const usize mask = slots - 1;
  for (usize b = 2; b < nodes_.size(); ++b) {
    const auto [v, lo, hi] = nodes_[b];
    const u64 h = unique_hash(v, lo.id, hi.id);
    usize at = static_cast<usize>(h) & mask;
    while (unique_[at] != 0) at = (at + 1) & mask;
    unique_[at] = unique_slot(h, static_cast<u32>(b));
  }
}

Bool Bools::mk(u32 v, Bool lo, Bool hi) { return mk_bounded(v, lo, hi, kMaxNodes).value_or(kFalse); }

std::optional<Bool> Bools::mk_bounded(u32 v, Bool lo, Bool hi, usize limit) {
  if (lo == hi) return lo;
  const u64 h = unique_hash(v, lo.id, hi.id);
  const u32 tag = unique_slot(h, 0);
  const usize mask = unique_.size() - 1;
  usize at = static_cast<usize>(h) & mask;
  for (;;) {
    const u32 slot = unique_[at];
    if (slot == 0) break;
    const u32 b = slot & ((u32{1} << kNodeBits) - 1);
    if ((slot ^ b) == tag && nodes_[b] == Node{v, lo, hi}) return Bool{b};
    at = (at + 1) & mask;
  }
  if (nodes_.size() >= kMaxNodes) {
    // The caller fails once it sees `overflow`.
    overflow_ = true;
    return std::nullopt;
  }
  if (nodes_.size() >= limit) return std::nullopt;
  const Bool b{static_cast<u32>(nodes_.size())};
  nodes_.emplace_back(v, lo, hi);
  if (2 * (nodes_.size() - 2) > unique_.size()) {
    remake_unique(2 * unique_.size());
  } else {
    unique_[at] = unique_slot(h, b.id);
  }
  return b;
}

std::pair<Bool, Bool> Bools::split(Bool b, u32 v) const {
  const auto [bv, lo, hi] = nodes_[b.id];
  if (bv == v) return {lo, hi};
  return {b, b};
}

Bool Bools::ite(Bool f, Bool g, Bool h) {
  if (f == kTrue || g == h) return g;
  if (f == kFalse) return h;
  if (g == kTrue && h == kFalse) return f;
  if (const auto hit = memo_.find(f.id, g.id, h.id)) return *hit;
  const auto top = [&](Bool b) { return std::get<0>(nodes_[b.id]); };
  const u32 v = std::min({top(f), top(g), top(h)});
  const auto [f0, f1] = split(f, v);
  const auto [g0, g1] = split(g, v);
  const auto [h0, h1] = split(h, v);
  const Bool lo = ite(f0, g0, h0);
  const Bool hi = ite(f1, g1, h1);
  const Bool r = mk(v, lo, hi);
  memo_.insert(f.id, g.id, h.id, r);
  return r;
}

std::optional<Bool> Bools::ite_bounded(Bool f, Bool g, Bool h, usize limit) {
  if (f == g) g = kTrue;
  if (f == h) h = kFalse;
  if (f == kTrue || g == h) return g;
  if (f == kFalse) return h;
  if (g == kTrue && h == kFalse) return f;
  if (const auto hit = memo_.find(f.id, g.id, h.id)) return *hit;
  const auto top = [&](Bool b) { return std::get<0>(nodes_[b.id]); };
  const u32 v = std::min({top(f), top(g), top(h)});
  const auto [f0, f1] = split(f, v);
  const auto [g0, g1] = split(g, v);
  const auto [h0, h1] = split(h, v);
  const auto lo = ite_bounded(f0, g0, h0, limit);
  if (!lo) return std::nullopt;
  const auto hi = ite_bounded(f1, g1, h1, limit);
  if (!hi) return std::nullopt;
  const auto r = mk_bounded(v, *lo, *hi, limit);
  if (!r) return std::nullopt;
  memo_.insert(f.id, g.id, h.id, *r);
  return r;
}

Bool Bools::and_(Bool a, Bool b) { return ite(a, b, kFalse); }
Bool Bools::or_(Bool a, Bool b) { return ite(a, kTrue, b); }
Bool Bools::not_(Bool a) { return ite(a, kFalse, kTrue); }
Bool Bools::xor_(Bool a, Bool b) {
  const Bool nb = not_(b);
  return ite(a, nb, b);
}

bool Bools::meet(std::span<const std::pair<Bool, bool>> all) const {
  Meets seen;
  return meet_seen(all, seen);
}

bool Bools::meet_seen(std::span<const std::pair<Bool, bool>> all, Meets& seen) const {
  usize budget = kMaxMeet;
  std::vector<u32> work;
  work.reserve(all.size());
  for (const auto& [b, holds] : all) work.push_back(b.id << 1 | u32{holds});
  return meet_in(0, work, budget, seen);
}

// The search of meet for the conditions work[at..] (a node doubled, plus one
// where it must hold), which it takes off `work`.
//
// The search is a case split on the top variable, and the cofactors of a few
// large functions come down to the same conditions over and over (a block's
// reach under a mask and under its negation share most of their nodes), so
// splitting each anew is exponential where the distinct conditions are few.
// `seen` keeps the conditions that no lane satisfies, and meeting one of
// them again costs nothing: the budget counts the splits this search makes,
// and it gives up only when the distinct conditions are that many.
bool Bools::meet_in(usize at, std::vector<u32>& work, usize& budget, Meets& seen) const {
  // Constants either fail or say nothing.
  usize kept = at;
  for (usize i = at; i < work.size(); ++i) {
    const u32 b = work[i] >> 1;
    const bool holds = (work[i] & 1) != 0;
    if (b > kTrue.id) {
      work[kept] = work[i];
      ++kept;
    } else if ((b == kTrue.id) != holds) {
      work.resize(at);
      return false;
    }
  }
  work.resize(kept);
  if (kept == at || budget == 0) {
    work.resize(at);
    return true;
  }
  // As a set: neither order nor repeats change the search.
  std::sort(work.begin() + static_cast<std::ptrdiff_t>(at), work.end());
  usize end = at + 1;
  for (usize i = at + 1; i < kept; ++i) {
    if (work[i] != work[end - 1]) {
      work[end] = work[i];
      ++end;
    }
  }
  work.resize(end);
  if (seen.none.contains(std::span<const u32>(work.data() + at, end - at))) {
    work.resize(at);
    return false;
  }
  --budget;
  u32 v = kTerminal;
  for (usize i = at; i < end; ++i) v = std::min(v, std::get<0>(nodes_[work[i] >> 1]));
  bool found = false;
  for (const bool value : {false, true}) {
    for (usize i = at; i < end; ++i) {
      const u32 code = work[i];
      const auto [lo, hi] = split(Bool{code >> 1}, v);
      work.push_back((value ? hi : lo).id << 1 | (code & 1));
    }
    if (meet_in(end, work, budget, seen)) {
      found = true;
      break;
    }
  }
  if (!found && seen.none.size() < kMaxMeets)
    seen.none.emplace(work.begin() + static_cast<std::ptrdiff_t>(at), work.begin() + static_cast<std::ptrdiff_t>(end));
  work.resize(at);
  return found;
}

bool Bools::implies(Bool a, Bool b) {
  const Bool nb = not_(b);
  return and_(a, nb) == kFalse;
}

Bool Bools::forget(Bool b, usize from, detail::BoolMap& memo) {
  return forget_if(b, [from](usize born) { return born >= from; }, memo);
}

Bool Bools::restrict(Bool b, u32 v, bool value, detail::BoolMap& memo) {
  const auto [bv, lo, hi] = nodes_[b.id];
  if (bv == kTerminal || bv > v) return b;
  if (bv == v) return value ? hi : lo;
  if (const auto it = memo.find(b.id); it != memo.end()) return it->second;
  const Bool l = restrict(lo, v, value, memo);
  const Bool h = restrict(hi, v, value, memo);
  const Bool r = mk(bv, l, h);
  memo[b.id] = r;
  return r;
}

std::optional<Bool> Bools::var(const Atom& atom) {
  const auto it = ids_.find(atom);
  if (it == ids_.end()) return std::nullopt;
  return mk(it->second, kFalse, kTrue);
}

Bool Bools::compose(Bool b, Bool var, Bool f) {
  if (var.id >= nodes_.size()) return b;
  const u32 v = std::get<0>(nodes_[var.id]);
  if (v == kTerminal) return b;
  detail::BoolMap memo_hi, memo_lo;
  const Bool hi = restrict(b, v, true, memo_hi);
  const Bool lo = restrict(b, v, false, memo_lo);
  return ite(f, hi, lo);
}

Bool Bools::given(Bool b, Bool known) {
  for (const u32 v : vars(b)) {
    const Bool x = mk(v, kFalse, kTrue);
    const Bool nx = not_(x);
    if (implies(known, x)) {
      detail::BoolMap memo;
      b = restrict(b, v, true, memo);
    } else if (implies(known, nx)) {
      detail::BoolMap memo;
      b = restrict(b, v, false, memo);
    }
  }
  return b;
}

u32 Bools::next_seen_epoch() {
  if (seen_.size() < nodes_.size()) seen_.resize(nodes_.size(), 0);
  if (++seen_epoch_ == 0) {
    std::ranges::fill(seen_, u32{0});
    seen_epoch_ = 1;
  }
  return seen_epoch_;
}

usize Bools::dag_size(Bool b, usize cap) {
  if (b.id <= kTrue.id) return 0;
  const auto [v, lo, hi] = nodes_[b.id];
  if (v == kTerminal) return 0;
  if (lo.id <= kTrue.id && hi.id <= kTrue.id) return 1;
  if (cap == 0) return 1;
  const u32 mark = next_seen_epoch();
  stack_.clear();
  stack_.push_back(b);
  seen_[b.id] = mark;
  usize count = 1;
  while (!stack_.empty()) {
    const Bool u = stack_.back();
    stack_.pop_back();
    const auto [uv, l, h] = nodes_[u.id];
    (void)uv;
    for (const Bool child : {l, h}) {
      if (child.id <= kTrue.id || seen_[child.id] == mark) continue;
      seen_[child.id] = mark;
      ++count;
      if (count > cap) return count;
      stack_.push_back(child);
    }
  }
  return count;
}

void Bools::prepare_known(Bool known) {
  if (last_known_ == known) return;
  const usize n = atoms_.size();
  forced_.assign(n, 0);
  has_forced_ = false;
  if (n > 0) {
    branch_seen_.assign(n, 0);
    diff_.assign(n + 1, 0);
    const u32 root_v = std::get<0>(nodes_[known.id]);
    if (root_v > 0 && root_v <= n) {
      diff_[0] += 1;
      diff_[root_v] -= 1;
    }
    const u32 mark = next_seen_epoch();
    stack_.clear();
    stack_.push_back(known);
    seen_[known.id] = mark;
    while (!stack_.empty()) {
      const Bool u = stack_.back();
      stack_.pop_back();
      const auto [v, lo, hi] = nodes_[u.id];
      if (v == kTerminal) continue;
      const usize vu = v;
      for (const auto& [child, bit] : {std::pair{lo, u8{1}}, std::pair{hi, u8{2}}}) {
        if (child == kFalse) continue;
        branch_seen_[vu] |= bit;
        usize cv = n;
        if (child != kTrue) {
          if (seen_[child.id] != mark) {
            seen_[child.id] = mark;
            stack_.push_back(child);
          }
          cv = std::get<0>(nodes_[child.id]);
        }
        if (vu + 1 < cv) {
          diff_[vu + 1] += 1;
          diff_[cv] -= 1;
        }
      }
    }
    i32 skipped = 0;
    for (usize v = 0; v < n; ++v) {
      skipped += diff_[v];
      if (skipped == 0 && (branch_seen_[v] == 1 || branch_seen_[v] == 2)) {
        forced_[v] = branch_seen_[v];
        has_forced_ = true;
      }
    }
  }
  if (has_forced_) {
    restrict_memo_.reset();
    last_care_rem_ = restrict_forced(known, kMaxNodes - 1).value_or(known);
  } else {
    last_care_rem_ = known;
  }
  last_known_ = known;
}

std::optional<Bool> Bools::restrict_forced(Bool b, usize limit) {
  const auto [bv, lo, hi] = nodes_[b.id];
  if (bv == kTerminal) return b;
  if (const auto hit = restrict_memo_.find(b.id, 0)) return *hit;
  const u8 f = bv < forced_.size() ? forced_[bv] : u8{0};
  std::optional<Bool> r;
  if (f == 1) {
    r = restrict_forced(lo, limit);
  } else if (f == 2) {
    r = restrict_forced(hi, limit);
  } else {
    const auto l = restrict_forced(lo, limit);
    if (!l) return std::nullopt;
    const auto h = restrict_forced(hi, limit);
    if (!h) return std::nullopt;
    r = mk_bounded(bv, *l, *h, limit);
  }
  if (r) restrict_memo_.insert(b.id, 0, *r);
  return r;
}

std::optional<Bool> Bools::restrict_care(Bool f, Bool c, usize limit) {
  if (f.id <= kTrue.id || c == kTrue) return f;
  if (c == kFalse) return std::nullopt;
  if (f == c) return kTrue;
  if (const auto hit = restrict_memo_.find(f.id, c.id)) return *hit;
  const auto [vf, f0, f1] = nodes_[f.id];
  const auto [vc, c0, c1] = nodes_[c.id];
  std::optional<Bool> r;
  if (vc < vf) {
    const auto proj = ite_bounded(c0, kTrue, c1, limit);
    if (!proj) return std::nullopt;
    r = restrict_care(f, *proj, limit);
  } else if (vf < vc) {
    const auto lo = restrict_care(f0, c, limit);
    if (!lo) return std::nullopt;
    const auto hi = restrict_care(f1, c, limit);
    if (!hi) return std::nullopt;
    r = mk_bounded(vf, *lo, *hi, limit);
  } else if (c0 == kFalse) {
    r = restrict_care(f1, c1, limit);
  } else if (c1 == kFalse) {
    r = restrict_care(f0, c0, limit);
  } else {
    const auto lo = restrict_care(f0, c0, limit);
    if (!lo) return std::nullopt;
    const auto hi = restrict_care(f1, c1, limit);
    if (!hi) return std::nullopt;
    r = mk_bounded(vf, *lo, *hi, limit);
  }
  if (r) restrict_memo_.insert(f.id, c.id, *r);
  return r;
}

Bool Bools::safe_restrict(Bool b, Bool known) {
  if (b.id <= kTrue.id || known == kTrue || overflow_) return b;
  if (known == kFalse) {
    Bool cur = b;
    for (;;) {
      const auto [v, lo, hi] = nodes_[cur.id];
      (void)lo;
      if (v == kTerminal) return cur;
      cur = hi;
    }
  }
  if (b == known) return kTrue;
  if (nodes_.size() >= kMaxNodes - 1) return b;
  prepare_known(known);
  Bool base = b;
  if (has_forced_) {
    restrict_memo_.reset();
    const auto sub = restrict_forced(b, kMaxNodes - 1);
    if (!sub) return b;
    base = *sub;
  }
  if (base.id <= kTrue.id || overflow_) return base;
  const auto [bv, blo, bhi] = nodes_[base.id];
  (void)bv;
  if (blo.id <= kTrue.id && bhi.id <= kTrue.id) return base;
  const Bool c = last_care_rem_;
  if (c.id <= kTrue.id) return base;
  if (base == c) return kTrue;
  const usize base_size = dag_size(base, 512);
  const usize room = std::max<usize>(256, base_size * 4);
  const usize limit = std::min(kMaxNodes - 1, nodes_.size() + room);
  if (nodes_.size() >= limit) return base;
  restrict_memo_.reset();
  const auto r = restrict_care(base, c, limit);
  if (!r || *r == base) return base;
  if (r->id <= kTrue.id || dag_size(*r, base_size - 1) < base_size) return *r;
  return base;
}

Bool Bools::given_or_restricted(Bool b, Bool known) {
  return safe_restrict_enabled() ? safe_restrict(b, known) : given(b, known);
}

std::optional<Bool> Reordered::import(const Bools& of, Bool x) {
  const Bool r = b_.import_node(of, x, from_);
  if (b_.overflowed()) return std::nullopt;
  return r;
}

std::optional<Bool> Structured::mask_bits(Value low, std::optional<Value> high) const {
  if (high) {
    const auto it = paired_masks_.find(Key{low, *high});
    return it == paired_masks_.end() ? std::nullopt : std::optional(it->second);
  }
  const auto it = masks.find(low);
  return it == masks.end() ? std::nullopt : std::optional(it->second);
}

std::set<Value> live_quad_sources(const Program& program) {
  std::set<Value> sources;
  for (const auto& block : program.blocks)
    for (const auto& inst : block.insts)
      if (inst.name().starts_with("s_wqm_b"))
        for (const auto& [reg, value] : inst.reads)
          if (reg.is_s()) sources.insert(value);
  return sources;
}

// ---- the pass ---------------------------------------------------------------

namespace detail {

// A mask join taken as `value` in every lane that reaches `block`: each
// incoming mask held (or failed) on its edge.
struct Join {
  usize block;
  Value id;  // the phi value naming the join
  bool value;
  bool derived;
  std::vector<Key> args;
};

// A mask join represented as Atom::Phi, whose incoming edge masks are
// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
  usize block;
  Value id;
  bool derived;
  std::vector<Key> args;
};

struct SopMasks {
  std::optional<std::pair<Key, Bool>> dst;
  std::optional<std::pair<Key, Bool>> exec;
  bool derived = false;     // some operand derives from EXEC or a VALU result
  std::optional<Bool> scc;  // for branches: SCC ("result is not zero") per lane
};

using Execs = std::vector<std::vector<std::optional<Bool>>>;
using At = std::pair<usize, usize>;

struct Lanes {
  const Program& p;
  std::vector<usize> order;
  std::vector<usize> index;  // reverse-postorder index per block
  // Per block, in predecessor order: (block, over its taken edge).
  std::vector<std::vector<std::pair<usize, bool>>> incoming;
  std::unordered_map<u32, At> defs;  // block and instruction index writing each value
  std::unordered_map<u32, At> phis;  // block and index of each phi value
  // Mask joins found wrong when resolved to a constant: atoms instead.
  std::set<Value> unresolved;
  // Phi ids whose joins depend on EXEC or VALU results (including along
  // back edges), carried across resets so their joins stay in `masks`.
  std::set<Value> derived_phis;
  Bools b;
  std::map<Key, Bool> masks;  // masks derived from EXEC and VALU results
  MaskOrder mask_order;       // of `masks`, as the Rust's table yields them
  std::map<Key, Bool> other;  // other values read as masks: constants, uniform selects, opaque ones
  // Pairs read as masks that `mask` does not see: carry-ins, and pairs joins take over back edges.
  std::vector<Key> seen;
  // For branches: SCC of a mask operation ("some lane is set") as the lane's own bit.
  std::unordered_map<u32, Bool> scc_lane;
  std::vector<Join> joins;  // joins resolved to a constant, to check once all edges are known
  // Atom::Phi joins created in the current pass, resolved in check_joins and exported in finish.
  std::vector<PhiJoin> phi_joins;
  std::set<Value> phi_join_ids;
  std::vector<Bool> first;                // per block: what a lane knows on entry, over forward edges only
  std::vector<std::optional<Bool>> when;  // per block ending in a branch: when a lane takes it
  std::set<Value> active;
  std::set<usize> wide;
  // SCC values of scc_lane that are set when EVERY lane's bit is (s_cmp_eq
  // of two masks: "no lane differs"); the others are set when some lane's is.
  std::set<Value> scc_every;
  std::vector<std::optional<bool>> wave_any;
  std::vector<std::optional<Bool>> left;
  std::set<Value> quad_sources;  // live_quad_sources; empty inside without_live_quads
  // For branches: SCC of a kill (Atom::QuadLive), in place of scc_lane's.
  std::unordered_map<u32, Bool> scc_quad;

  explicit Lanes(const Program& program) : p(program) {}

  std::expected<void, ShaderError> init() {
    const auto& blocks = p.blocks;
    const usize n = blocks.size();
    // (the Rust indexes with these and panics)
    for (const auto& block : blocks)
      for (const usize s : block.exit.successors())
        if (s >= n) return std::unexpected(ShaderError::isa(0, kMalformedProgram));
    order = ir::reverse_postorder(blocks);
    index.assign(n, kNever);
    for (usize i = 0; i < order.size(); ++i) index[order[i]] = i;
    // ir::build splits irreducible loops; checked again because everything
    // here assumes a reducible graph.
    if (const auto edge = ir::irreducible_edge(blocks, order, index))
      return std::unexpected(ShaderError::unsupported(blocks[edge->first].offset, "irreducible control flow"));
    incoming.assign(n, {});
    for (usize bi = 0; bi < n; ++bi) {
      const auto& block = blocks[bi];
      const auto succ = block.exit.successors();
      for (usize k = 0; k < succ.size(); ++k) incoming[succ[k]].emplace_back(bi, k == 0);
      for (usize i = 0; i < block.phis.size(); ++i) phis[block.phis[i].value.id] = {bi, i};
      for (usize i = 0; i < block.insts.size(); ++i)
        for (const auto& [reg, v] : block.insts[i].writes) defs[v.id] = {bi, i};
    }
    for (usize bi = 0; bi < n; ++bi) {
      if (blocks[bi].preds.size() != incoming[bi].size())
        return std::unexpected(ShaderError::isa(0, kMalformedProgram));
      for (const auto& phi : blocks[bi].phis)
        if (phi.args.size() != incoming[bi].size()) return std::unexpected(ShaderError::isa(0, kMalformedProgram));
    }
    first.assign(n, kFalse);
    when.assign(n, std::nullopt);
    wave_any.assign(n, std::nullopt);
    left.assign(n, std::nullopt);
    if (live_quads) quad_sources = live_quad_sources(p);
    return {};
  }

  void reset() {
    b = Bools();
    masks.clear();
    mask_order.clear();
    other.clear();
    seen.clear();
    scc_lane.clear();
    scc_quad.clear();
    scc_every.clear();
    std::ranges::fill(wave_any, std::nullopt);
    joins.clear();
    phi_joins.clear();
    phi_join_ids.clear();
    std::ranges::fill(first, kFalse);
    std::ranges::fill(when, std::nullopt);
    std::ranges::fill(left, std::nullopt);
    active.clear();
  }

  void set_mask(const Key& k, Bool m) {
    masks[k] = m;
    mask_order.insert(k);
  }
  [[nodiscard]] std::optional<At> def_of(Value v) const {
    const auto it = defs.find(v.id);
    return it == defs.end() ? std::nullopt : std::optional(it->second);
  }
  [[nodiscard]] std::optional<At> phi_of(Value v) const {
    const auto it = phis.find(v.id);
    return it == phis.end() ? std::nullopt : std::optional(it->second);
  }
  // The mask recorded for `k`, derived or not.
  [[nodiscard]] std::optional<Bool> known_mask(const Key& k) const {
    if (const auto it = masks.find(k); it != masks.end()) return it->second;
    if (const auto it = other.find(k); it != other.end()) return it->second;
    return std::nullopt;
  }

  // The pair `inst` reads (or writes) at scalar code `code`.
  [[nodiscard]] std::optional<Key> key(const Inst& inst, bool write, u8 code) const {
    const auto value = [&](u8 c) { return write ? inst.write(Reg::s(c)) : inst.read(Reg::s(c)); };
    const auto lo = value(code);
    if (!lo) return std::nullopt;
    if (!p.wave64) return Key{*lo, *lo};
    // (the Rust's release build wraps past code 255 too)
    const auto hi = value(static_cast<u8>(code + 1));
    if (!hi) return std::nullopt;
    return Key{*lo, *hi};
  }
  [[nodiscard]] std::optional<Key> key_read(const Inst& inst, u8 code) const { return key(inst, false, code); }
  [[nodiscard]] std::optional<Key> key_write(const Inst& inst, u8 code) const { return key(inst, true, code); }

  [[nodiscard]] usize born(Value v) const {
    if (const auto d = def_of(v)) return index[d->first];
    if (const auto f = phi_of(v)) return index[f->first];
    return 0;
  }

  Bool exec(const Inst& inst) {
    if (const auto k = key_read(inst, ir::kExec)) return mask(*k).first;
    return kTrue;
  }

  // Lane masks, branch conditions and forward-edge knowledge, block by block
  // in reverse postorder; returns EXEC at each instruction reading it.
  Execs masks_in_order() {
    const auto input = [&](Reg reg) -> std::optional<Value> {
      for (const auto& [r, v] : p.inputs)
        if (r == reg) return v;
      return std::nullopt;
    };
    if (const auto lo = input(Reg::s(ir::kExec))) {
      const Value hi = p.wave64 ? input(Reg::s(ir::kExec + 1)).value_or(*lo) : *lo;
      set_mask(Key{*lo, hi}, kTrue);
      active.insert(*lo);
    }
    Execs execs;
    execs.reserve(p.blocks.size());
    for (const auto& block : p.blocks) execs.emplace_back(block.insts.size());
    for (usize n = 0; n < order.size(); ++n) {
      const usize bi = order[n];
      const auto& block = p.blocks[bi];
      Bool c = n == 0 ? kTrue : kFalse;
      for (usize k = 0; k < incoming[bi].size(); ++k) {
        const auto [q, taken] = incoming[bi][k];
        if (index[q] < n) {
          const Bool e = edge(first[q], q, taken);
          c = b.or_(c, e);
        }
      }
      first[bi] = c;
      // EXEC joined at the block's entry holds the lanes that arrive.
      for (const auto& phi : block.phis)
        if (phi.reg == Reg::s(ir::kExec)) active.insert(phi.value);
      // EXEC where known in this block (read or written so far).
      std::optional<Bool> now;
      for (usize i = 0; i < block.insts.size(); ++i) {
        const Inst& inst = block.insts[i];
        if (inst.read(Reg::s(ir::kExec))) {
          const Bool e = exec(inst);
          execs[bi][i] = e;
          now = e;
        }
        step(inst, now);
        if (const auto k = key_write(inst, ir::kExec)) now = known_mask(*k);
      }
      if (block.exit.kind == Exit::Branch && !block.insts.empty()) {
        const Inst& last = block.insts.back();
        when[bi] = branch(last);
        wave_any[bi] = wave_kind(last);
      }
      // A branch a stripped form left out: the block only goes on, and the lane's
      // condition for it is kept beside the path conditions (it narrows no edge).
      if (block.exit.kind == Exit::Jump && !block.insts.empty() && block.insts.back().name() == "s_cbranch_execz")
        left[bi] = branch(block.insts.back());
    }
    return execs;
  }

  // `c` narrowed by the branch at the end of `q` towards one successor.
  Bool edge(Bool c, usize q, bool taken) {
    // the wave's decision: it says nothing about this lane's own bit
    if (wide.contains(q)) return c;
    if (!when[q]) return c;
    const Bool w = *when[q];
    if (taken) return b.and_(c, w);
    const Bool nw = b.not_(w);
    return b.and_(c, nw);
  }

  // Joins whose constant fails on some edge, and joins that need another
  // pass because a later edge turned out to derive from EXEC or VALU.
  std::pair<std::vector<Value>, std::vector<Value>> check_joins(const std::vector<Bool>& cond) {
    std::vector<Value> wrong;
    std::vector<Value> new_derived;
    std::set<Value> seen_derived;
    usize j = 0;
    usize f = 0;
    // Checking an argument can resolve another join; it is checked too.
    while (j < joins.size() || f < phi_joins.size()) {
      while (j < joins.size()) {
        const usize block = joins[j].block;
        const Value id = joins[j].id;
        const bool value = joins[j].value;
        const bool was_derived = joins[j].derived;
        const std::vector<Key> args = joins[j].args;
        bool failed = false;
        for (usize n = 0; n < args.size(); ++n) {
          const auto [q, taken] = incoming[block][n];
          const Bool e = edge(cond[q], q, taken);
          auto [m, d] = mask(args[n]);
          if (!was_derived && d && !derived_phis.contains(id) && seen_derived.insert(id).second)
            new_derived.push_back(id);
          if (!value) m = b.not_(m);
          if (!failed && !b.implies(e, m)) {
            wrong.push_back(id);
            failed = true;
          }
        }
        ++j;
      }
      while (f < phi_joins.size()) {
        const Value id = phi_joins[f].id;
        const bool was_derived = phi_joins[f].derived;
        const std::vector<Key> args = phi_joins[f].args;
        for (const Key& a : args) {
          const bool d = mask(a).second;
          if (!was_derived && d && !derived_phis.contains(id) && seen_derived.insert(id).second)
            new_derived.push_back(id);
        }
        ++f;
      }
    }
    return {std::move(wrong), std::move(new_derived)};
  }

  std::expected<Structured, ShaderError> finish(const Execs& execs, const std::vector<Bool>& cond) {
    const std::vector<PhiJoin> taken_joins = std::move(phi_joins);
    phi_joins.clear();
    std::map<Value, std::vector<Bool>> phi_masks;
    // (per joined mask: its block, and what each edge brings where the edge is taken;
    // only where a stripped form left a branch out)
    const std::vector<ir::Left> sites = ir::left(p);
    struct Joined {
      Value id;
      usize block;
      std::vector<Bool> brought;
    };
    std::vector<Joined> joined;
    for (const PhiJoin& pj : taken_joins) {
      std::vector<Bool> brought;
      std::vector<Bool> in;
      in.reserve(pj.args.size());
      for (usize n = 0; n < pj.args.size(); ++n) {
        const auto [q, taken] = incoming[pj.block][n];
        const Bool e = edge(cond[q], q, taken);
        const Bool m = mask(pj.args[n]).first;
        if (!sites.empty()) brought.push_back(b.and_(m, e));
        in.push_back(b.given_or_restricted(m, e));
      }
      if (!sites.empty()) joined.push_back({pj.id, pj.block, std::move(brought)});
      phi_masks[pj.id] = std::move(in);
    }
    const bool restrict_on = safe_restrict_enabled();
    const auto& blocks = p.blocks;
    Execs guards;
    guards.reserve(blocks.size());
    detail::PairMemo guard_cache;
    constexpr Bool kNoGuard{0xFFFF'FFFEu};
    for (usize n = 0; n < blocks.size(); ++n) {
      const auto& block = blocks[n];
      const Bool cn = cond[n];
      std::vector<std::optional<Bool>> row;
      row.reserve(block.insts.size());
      for (usize i = 0; i < block.insts.size(); ++i) {
        const auto& fields = block.insts[i].fields;
        const std::optional<Bool> e = execs[n][i];
        if (!e || std::holds_alternative<gf::Sop>(fields) || std::holds_alternative<gf::Sopp>(fields) ||
            std::holds_alternative<gf::Smem>(fields)) {
          row.emplace_back();
        } else if (!restrict_on) {
          if (b.implies(cn, *e))
            row.emplace_back();
          else
            row.emplace_back(b.given(*e, cn));
        } else if (const auto cached = guard_cache.find(e->id, cn.id)) {
          if (*cached == kNoGuard)
            row.emplace_back();
          else
            row.emplace_back(*cached);
        } else {
          Bool g = kNoGuard;
          if (!b.implies(cn, *e)) {
            const Bool r = b.safe_restrict(*e, cn);
            if (r != kTrue) g = r;
          }
          guard_cache.insert(e->id, cn.id, g);
          if (g == kNoGuard)
            row.emplace_back();
          else
            row.emplace_back(g);
        }
      }
      guards.push_back(std::move(row));
    }
    std::vector<LaneExit> exits;
    exits.reserve(blocks.size());
    detail::PairMemo when_cache;
    for (usize n = 0; n < blocks.size(); ++n) {
      const Exit& x = blocks[n].exit;
      switch (x.kind) {
        case Exit::Jump:
          exits.push_back({LaneExit::Jump, {}, x.taken, 0});
          break;
        case Exit::End:
          exits.push_back({LaneExit::End, {}, 0, 0});
          break;
        case Exit::Indirect:
          exits.push_back({LaneExit::Indirect, {}, 0, 0});
          break;
        case Exit::Branch: {
          const Bool w = when[n].value_or(kFalse);
          const Bool cn = cond[n];
          Bool simplified;
          if (!restrict_on) {
            simplified = b.given(w, cn);
          } else if (const auto cached = when_cache.find(w.id, cn.id)) {
            simplified = *cached;
          } else {
            simplified = b.safe_restrict(w, cn);
            when_cache.insert(w.id, cn.id, simplified);
          }
          exits.push_back({LaneExit::Branch, simplified, x.taken, x.not_taken});
          break;
        }
      }
    }
    if (b.overflow_) return std::unexpected(kTooLarge);
    // Exports go by low dword. A low dword read with two high dwords (one
    // rewritten alone) names no one mask: it is left out, so lowering
    // refuses what reads it instead of taking the other pair's lanes 32-63.
    // Not where the low dword holds a number: see the shortcut in `mask`.
    std::map<Value, Value> high;
    std::set<Value> split;
    const auto pair_seen = [&](const Key& k) {
      if (high.try_emplace(k.first, k.second).first->second != k.second) split.insert(k.first);
    };
    for (const auto& [k, m] : masks) pair_seen(k);
    for (const auto& [k, m] : other) pair_seen(k);
    for (const Key& k : seen) pair_seen(k);
    std::erase_if(masks, [&](const auto& entry) { return split.contains(entry.first.first); });
    std::erase_if(active, [&](const Value& lo) { return split.contains(lo); });
    std::map<usize, Bool> left_out;
    std::set<At> revived;
    std::set<usize> leaks;
    for (const ir::Left& site : sites) {
      if (!left[site.block]) continue;
      const Bool gone = *left[site.block];
      const Bool stayed = b.not_(gone);
      // Masks joined inside the region (the lanes still in a loop, the lanes of
      // either arm of a branch) hold only lanes that stayed if every edge brings
      // only such lanes, taking the same of the other joins: the largest set of
      // joins for which that holds, found by dropping the ones that fail.
      std::vector<usize> tame;
      for (usize j = 0; j < joined.size(); ++j)
        if (site.region[joined[j].block]) tame.push_back(j);
      Bool known = kTrue;
      for (;;) {
        known = kTrue;
        for (const usize j : tame) {
          const Bool phi = b.atom(Atom::phi(joined[j].id), index[joined[j].block]);
          const Bool no = b.not_(phi);
          const Bool within = b.or_(no, stayed);
          known = b.and_(known, within);
        }
        const usize before = tame.size();
        std::erase_if(tame, [&](usize j) {
          for (const Bool brought : joined[j].brought) {
            const Bool m = b.and_(brought, known);
            if (!b.implies(m, stayed)) return true;
          }
          return false;
        });
        if (tame.size() == before) break;
      }
      for (usize x = 0; x < blocks.size(); ++x) {
        if (!site.region[x]) continue;
        for (usize i = 0; i < execs[x].size(); ++i) {
          if (!execs[x][i]) continue;
          Bool e = b.and_(*execs[x][i], cond[x]);
          e = b.and_(e, known);
          if (!b.implies(e, stayed)) revived.emplace(x, i);
        }
      }
      // EXEC as the region leaves it: joined after the region from one of its blocks, or
      // written in it and read after it. (A pair no instruction reads as a mask is no
      // one's EXEC.)
      std::vector<std::pair<Key, Bool>> handed;
      for (usize t = 0; t < blocks.size(); ++t) {
        if (site.region[t]) continue;
        const auto& block = blocks[t];
        const auto arg = [&](Reg reg, usize n) -> std::optional<Value> {
          for (const auto& phi : block.phis)
            if (phi.reg == reg) return phi.args[n];
          return std::nullopt;
        };
        for (usize n = 0; n < incoming[t].size(); ++n) {
          const auto [q, taken] = incoming[t][n];
          if (!site.region[q]) continue;
          const auto lo = arg(Reg::s(ir::kExec), n);
          if (!lo) continue;
          const Value hi = p.wave64 ? arg(Reg::s(ir::kExec + 1), n).value_or(*lo) : *lo;
          const Bool e = edge(cond[q], q, taken);
          handed.emplace_back(Key{*lo, hi}, e);
        }
        for (const auto& inst : block.insts) {
          const auto k = key_read(inst, ir::kExec);
          if (!k) continue;
          auto made = def_of(k->first);
          if (!made) made = phi_of(k->first);
          if (made && site.region[made->first]) handed.emplace_back(*k, kTrue);
        }
      }
      for (const auto& [k, e] : handed) {
        const auto found = known_mask(k);
        if (!found) continue;
        Bool m = b.and_(*found, e);
        m = b.and_(m, known);
        if (!b.implies(m, stayed)) leaks.insert(site.block);
      }
      left_out[site.block] = b.given_or_restricted(gone, cond[site.block]);
    }
    if (!sites.empty() && b.overflow_) return std::unexpected(kTooLarge);
    Structured s;
    for (const auto& [k, m] : masks) s.masks[k.first] = m;
    // (where two masks share a high dword, the later one of the Rust's table stays)
    for (const auto& k : mask_order.buckets())
      if (k && k->first != k->second && masks.contains(*k)) s.highs[k->second] = k->first;
    for (const auto& [scc, m] : scc_lane)
      if (!scc_every.contains(Value{scc})) s.scc_some[Value{scc}] = m;
    if (p.wave64) s.paired_masks_ = std::move(masks);
    s.active = std::move(active);
    s.wide = std::move(wide);
    s.wave_any = std::move(wave_any);
    s.phi_masks = std::move(phi_masks);
    s.left = std::move(left_out);
    s.revived = std::move(revived);
    s.leaks = std::move(leaks);
    s.bools = std::move(b);
    s.exits = std::move(exits);
    s.guards = std::move(guards);
    s.reach = cond;
    return s;
  }

  // The mask a value pair holds, and whether it derives from EXEC or a VALU result.
  std::pair<Bool, bool> mask(Key k) {
    if (const auto it = masks.find(k); it != masks.end()) return {it->second, true};
    if (const auto it = other.find(k); it != other.end()) return {it->second, false};
    Bool m;
    bool derived = false;
    if (const auto joined = join(k)) {
      std::tie(m, derived) = *joined;
    } else {
      const auto lo = def_of(k.first);
      const auto hi = def_of(k.second);
      const auto def = [&](const At& d) -> const Inst& { return p.blocks[d.first].insts[d.second]; };
      std::optional<Bool> made;
      if (lo && hi && *lo == *hi)
        if (const auto r = sop(def(*lo)); r && r->dst) made = r->dst->second;
      // What an EXEC write the pass does not follow leaves there.
      const auto exec_write = [&](const std::optional<At>& d, Value v) {
        if (!d) return false;
        const Inst& i = def(*d);
        return i.write(Reg::s(ir::kExec)) == std::optional(v) || i.write(Reg::s(ir::kExec + 1)) == std::optional(v);
      };
      derived = exec_write(lo, k.first) || exec_write(hi, k.second);
      // The atom holds both dwords as read here, so each lane tests its own
      // half however the two were written.
      if (made) {
        m = *made;
      } else {
        const usize at = std::max(born(k.first), born(k.second));
        m = b.atom(Atom::opaque(k.first, k.second), at);
      }
    }
    if (derived)
      set_mask(k, m);
    else
      other[k] = m;
    return {m, derived};
  }

  // A mask joined by phis at a block entry, and whether a mask coming in on
  // a forward edge derives from EXEC or a VALU result. Where every lane
  // arriving so far has the incoming mask set (or clear), the join is that
  // constant, for a lane can only read it after arriving.
  std::optional<std::pair<Bool, bool>> join(Key k) {
    const auto lo = phi_of(k.first);
    const auto hi = phi_of(k.second);
    if (lo && hi && lo->first != hi->first) return std::nullopt;
    if (!lo && !hi) return std::nullopt;
    const usize block = lo ? lo->first : hi->first;
    const auto& target = p.blocks[block];
    const auto arg = [&](const std::optional<At>& phi, Value own, usize n) {
      return phi ? target.phis[phi->second].args[n] : own;
    };
    std::vector<Key> args;
    args.reserve(target.preds.size());
    for (usize n = 0; n < target.preds.size(); ++n) args.emplace_back(arg(lo, k.first, n), arg(hi, k.second, n));
    const Value id = lo ? k.first : k.second;
    bool derived = derived_phis.contains(id);
    // (edge condition, mask) per forward edge; back edges come later.
    std::vector<std::pair<Bool, Bool>> forward;
    for (usize n = 0; n < args.size(); ++n) {
      const auto [q, taken] = incoming[block][n];
      if (index[q] < index[block]) {
        const auto [m, d] = mask(args[n]);
        derived |= d;
        const Bool e = edge(first[q], q, taken);
        forward.emplace_back(e, m);
      } else {
        seen.push_back(args[n]);
      }
    }
    if (forward.size() == args.size() && !forward.empty() &&
        std::ranges::all_of(forward, [&](const auto& f) { return f.second == forward.front().second; }))
      return std::pair{forward.front().second, derived};
    if (!unresolved.contains(id)) {
      for (const bool value : {true, false}) {
        bool holds = true;
        for (const auto& [e, m0] : forward) {
          const Bool m = value ? m0 : b.not_(m0);
          if (!b.implies(e, m)) {
            holds = false;
            break;
          }
        }
        if (holds) {
          joins.push_back({block, id, value, derived, std::move(args)});
          return std::pair{value ? kTrue : kFalse, derived};
        }
      }
    }
    if (phi_join_ids.insert(id).second) phi_joins.push_back({block, id, derived, std::move(args)});
    return std::pair{b.atom(Atom::phi(id), index[block]), derived};
  }

  std::optional<std::pair<Bool, bool>> operand(const Inst& inst, const Operand& op) {
    const auto constant = [&](u64 v) {
      if (!p.wave64) v &= 0xFFFF'FFFFull;
      if (v == 0) return kFalse;
      if (v == (~u64{0} >> (p.wave64 ? 0 : 32))) return kTrue;
      return b.atom(Atom::bits(v), 0);
    };
    switch (op.kind) {
      case Operand::Scalar: {
        if (op.code == gfx10::kNull) return std::nullopt;
        const auto k = key_read(inst, op.code);
        if (!k) return std::nullopt;
        return mask(*k);
      }
      case Operand::Const: {
        if (op.code < 128 || op.code > 208) return std::nullopt;
        const i64 v = op.code <= 192 ? i64{op.code} - 128 : 192 - i64{op.code};
        return std::pair{constant(static_cast<u64>(v)), false};
      }
      case Operand::Literal:
        return std::pair{constant(u64{op.literal}), false};
      default:
        return std::nullopt;
    }
  }

  // Lane-mask meaning of a lane-width scalar operation.
  std::optional<SopMasks> sop(const Inst& inst) {
    const auto* fields = std::get_if<gf::Sop>(&inst.fields);
    if (!fields) return std::nullopt;
    const auto& src = fields->src;
    const std::string_view width = p.wave64 ? "_b64" : "_b32";
    const auto unprefixed = strip_prefix(inst.name(), "s_");
    if (!unprefixed) return std::nullopt;
    const auto stripped = strip_suffix(*unprefixed, width);
    if (!stripped) return std::nullopt;
    const std::string_view op = *stripped;
    std::optional<Key> dst;
    if (fields->dst && fields->dst->kind == Operand::Scalar && fields->dst->code != gfx10::kNull)
      dst = key_write(inst, fields->dst->code);
    const std::optional<Key> exec_out = key_write(inst, ir::kExec);
    std::optional<bool> save;
    std::string_view f = op;
    if (const auto s = strip_suffix(op, "_saveexec")) {
      save = true;
      f = *s;
    } else if (const auto w = strip_suffix(op, "_wrexec")) {
      save = false;
      f = *w;
    }
    bool derived = exec_out.has_value() || save.has_value();
    const auto arg = [&](usize n) -> std::optional<Bool> {
      if (n >= src.size()) return std::nullopt;
      const auto r = operand(inst, src[n]);
      if (!r) return std::nullopt;
      derived |= r->second;
      return r->first;
    };
    const auto with = [&](std::optional<Key> k, Bool m) -> std::optional<std::pair<Key, Bool>> {
      if (!k) return std::nullopt;
      return std::pair{*k, m};
    };
    if (save) {
      const auto s = arg(0);
      if (!s) return std::nullopt;
      const Bool e = exec(inst);
      const auto made = combine(f, *s, e);
      if (!made) return std::nullopt;
      const Bool saved = *save ? e : *made;
      return SopMasks{with(dst, saved), with(exec_out, *made), derived, *made};
    }
    Bool result;
    std::optional<Bool> scc;
    if (op == "mov") {
      const auto a = arg(0);
      if (!a) return std::nullopt;
      result = *a;
    } else if (op == "not") {
      const auto a = arg(0);
      if (!a) return std::nullopt;
      result = b.not_(*a);
      scc = result;
    } else if (op == "wqm") {
      const auto a = arg(0);
      if (!a) return std::nullopt;
      const auto out = dst ? dst : exec_out;
      if (!out) return std::nullopt;
      const Value lo = out->first;
      const Bool q = b.atom(Atom::quad(lo), born(lo));
      result = b.or_(*a, q);
      scc = result;
    } else if (op == "cselect") {
      const auto a = arg(0);
      if (!a) return std::nullopt;
      const auto c = arg(1);
      if (!c) return std::nullopt;
      const auto read = inst.read(Reg::scc());
      if (!read) return std::nullopt;
      if (clear_after_loop(*read)) {
        result = *c;
      } else {
        const Bool u = b.atom(Atom::uniform(*read), born(*read));
        result = b.ite(u, *a, *c);
      }
    } else {
      const auto a = arg(0);
      if (!a) return std::nullopt;
      const auto c = arg(1);
      if (!c) return std::nullopt;
      const auto r = combine(op, *a, *c);
      if (!r) return std::nullopt;
      result = *r;
      scc = result;
    }
    return SopMasks{with(dst, result), with(exec_out, result), derived, scc};
  }

  // Whether SCC value `scc` is clear wherever it is read: the instruction
  // before an s_cbranch_execnz that closes a loop wrote it as "the EXEC it
  // leaves is not empty" (s_andn2_wrexec, say), and the wave leaves
  // do { .. } while (EXEC) with EXEC empty. A read inside the loop or behind
  // another way out of it sees a join of this value, not the value itself.
  [[nodiscard]] bool clear_after_loop(Value scc) const {
    const auto d = def_of(scc);
    if (!d) return false;
    const auto [bi, i] = *d;
    const auto& block = p.blocks[bi];
    if (i >= block.insts.size()) return false;
    const Inst& writer = block.insts[i];
    const Inst& last = block.insts.back();
    const auto e = writer.write(Reg::s(ir::kExec));
    const bool back = block.exit.kind == Exit::Branch && index[block.exit.taken] <= index[bi];
    return back && i + 2 == block.insts.size() && e.has_value() && last.name() == "s_cbranch_execnz" &&
           last.read(Reg::s(ir::kExec)) == e &&
           (!p.wave64 || last.read(Reg::s(ir::kExec + 1)) == writer.write(Reg::s(ir::kExec + 1)));
  }

  std::optional<Bool> combine(std::string_view f, Bool a, Bool c) {
    if (f == "and") return b.and_(a, c);
    if (f == "or") return b.or_(a, c);
    if (f == "xor") return b.xor_(a, c);
    if (f == "andn2") {
      const Bool nc = b.not_(c);
      return b.and_(a, nc);
    }
    if (f == "orn2") {
      const Bool nc = b.not_(c);
      return b.or_(a, nc);
    }
    if (f == "andn1") {
      const Bool na = b.not_(a);
      return b.and_(na, c);
    }
    if (f == "orn1") {
      const Bool na = b.not_(a);
      return b.or_(na, c);
    }
    if (f == "nand") {
      const Bool r = b.and_(a, c);
      return b.not_(r);
    }
    if (f == "nor") {
      const Bool r = b.or_(a, c);
      return b.not_(r);
    }
    if (f == "xnor") {
      const Bool r = b.xor_(a, c);
      return b.not_(r);
    }
    return std::nullopt;
  }

  // Records the masks `inst` defines; `exec_now` is EXEC there, if known.
  void step(const Inst& inst, std::optional<Bool> exec_now) {
    const std::string_view name = inst.name();
    if (const auto* s = std::get_if<gf::Sop>(&inst.fields)) {
      const auto& src = s->src;
      bool takes_mask = false;
      for (const Operand& o : src) {
        if (o.kind != Operand::Scalar || o.code == gfx10::kNull) continue;
        const auto k = key_read(inst, o.code);
        if (!k) continue;
        const bool phi = phis.contains(k->first.id) || phis.contains(k->second.id);
        const bool takes = masks.contains(*k) || (phi && mask(*k).second);
        takes_mask = takes_mask || takes;
      }
      const bool touches_exec = inst.write(Reg::s(ir::kExec)).has_value() || inst.read(Reg::s(ir::kExec)).has_value();
      if (takes_mask || touches_exec) {
        if (const auto r = sop(inst); r && r->derived) {
          for (const auto* out : {&r->dst, &r->exec}) {
            if (!*out) continue;
            const auto& [k, m] = **out;
            set_mask(k, m);
            // EXEC itself holds the lanes that run here.
            if ((r->exec && r->exec->first == k) || (exec_now && b.implies(m, *exec_now))) active.insert(k.first);
          }
          const auto scc = inst.write(Reg::scc());
          if (scc && r->scc) {
            scc_lane[scc->id] = *r->scc;
            // A kill: SCC is "the result is not zero", and s_wqm widens the
            // result into EXEC past the branch on it.
            if (r->dst && !r->exec && r->dst->second == *r->scc && quad_sources.contains(r->dst->first.first)) {
              const Value lo = r->dst->first.first;
              scc_quad[scc->id] = b.atom(Atom::quad_live(lo), born(lo));
            }
          }
        }
      }
      // s_cmp_eq/lg of a mask: "no lane differs" per lane.
      const std::string_view width = p.wave64 ? "64" : "32";
      const auto rest = strip_prefix(name, "s_cmp_");
      const auto scc = inst.write(Reg::scc());
      if (takes_mask && rest && scc) {
        const auto kind = strip_suffix(*rest, width);
        if (kind && (*kind == "eq_u" || *kind == "lg_u") && src.size() == 2) {
          const auto a = operand(inst, src[0]);
          const auto c = operand(inst, src[1]);
          if (a && c) {
            const Bool ne = b.xor_(a->first, c->first);
            const bool eq = rest->starts_with("eq");
            scc_lane[scc->id] = eq ? b.not_(ne) : ne;
            if (eq) scc_every.insert(*scc);
          }
        }
      }
      // s_bcnt1 of a mask every running lane sees alike (EXEC under a scalar
      // condition, or EXEC itself): its SCC, "some lane is set", is each lane's
      // own bit. A branch on it then reads no ballot.
      if (takes_mask && name.starts_with("s_bcnt1_i32_b") && scc && src.size() == 1) {
        const auto a = operand(inst, src[0]);
        if (a && a->second) {
          const Bool m = a->first;
          const Bool e = exec_now.value_or(kTrue);
          const Bool own = b.given_or_restricted(m, e);
          if (b.implies(m, e) &&
              std::ranges::all_of(b.support(own), [](const Atom& x) { return x.kind == Atom::Uniform; }))
            scc_lane[scc->id] = own;
        }
      }
    } else if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
      const Bool e = exec(inst);
      const auto lane = [&](const Key& k) {
        const Bool a = b.atom(Atom::lane(k.first), born(k.first));
        set_mask(k, b.and_(e, a));
        active.insert(k.first);
      };
      // A select reads a mask nothing else may: a join of compare results is
      // resolved here, as for EXEC. A carry-in is only recorded for `finish`:
      // resolving its join would turn a refusal into a per-lane phi, wrong
      // after a divergent branch.
      const bool select = name == "v_cndmask_b32";
      if ((select || name.contains("_co_ci_")) && v->src.size() > 2 && v->src[2].kind == Operand::Scalar &&
          v->src[2].code != gfx10::kNull) {
        if (const auto k = key_read(inst, v->src[2].code)) {
          if (select)
            (void)mask(*k);
          else
            seen.push_back(*k);
        }
      }
      if (name == "v_div_fmas_f32" || name == "v_div_fmas_f64")
        if (const auto k = key_read(inst, ir::kVcc)) (void)mask(*k);
      if (name.starts_with("v_cmpx")) {
        if (const auto k = key_write(inst, ir::kExec)) lane(*k);
      } else {
        const auto written = [&](const std::optional<Operand>& o) {
          if (!o || o->kind != Operand::Scalar) return;
          if (const auto k = key_write(inst, o->code)) lane(*k);
        };
        if (name.starts_with("v_cmp")) written(v->dst);
        written(v->carry);
      }
    }
  }

  // How the console decides the branch `inst` on a lane mask, in terms of
  // the lanes' own `when` (branch): taken when some lane's holds (true) or
  // when every lane's does (false). execnz/vccnz ask for some set bit,
  // execz/vccz for none; SCC of a mask operation is "some lane's bit is
  // set", SCC of s_cmp_eq of two masks is "every lane's is" (scc_every), and
  // scc0 branches on the opposite. None for a branch on a scalar condition.
  [[nodiscard]] std::optional<bool> wave_kind(const Inst& inst) const {
    const std::string_view n = inst.name();
    if (n == "s_cbranch_execnz" || n == "s_cbranch_vccnz") return true;
    if (n == "s_cbranch_execz" || n == "s_cbranch_vccz") return false;
    if (n == "s_cbranch_scc0" || n == "s_cbranch_scc1") {
      const auto scc = inst.read(Reg::scc());
      if (!scc || !scc_lane.contains(scc->id)) return std::nullopt;
      // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
      const bool every = scc_every.contains(*scc);
      return (n == "s_cbranch_scc1") != every;
    }
    return std::nullopt;
  }

  // The per-lane condition under which a block's closing branch is taken.
  Bool branch(const Inst& inst) {
    const Bool e = exec(inst);
    const std::string_view n = inst.name();
    if (n == "s_cbranch_execz") return b.not_(e);
    if (n == "s_cbranch_execnz") return e;
    if (n == "s_cbranch_vccz" || n == "s_cbranch_vccnz") {
      Bool vcc = kFalse;
      if (const auto k = key_read(inst, ir::kVcc)) vcc = mask(*k).first;
      const Bool any = b.and_(vcc, e);
      return n.ends_with("nz") ? any : b.not_(any);
    }
    const auto scc = inst.read(Reg::scc());
    if (!scc) return kFalse;
    Bool set;
    if (const auto q = scc_quad.find(scc->id); q != scc_quad.end())
      set = q->second;
    else if (const auto l = scc_lane.find(scc->id); l != scc_lane.end())
      set = l->second;
    else
      set = b.atom(Atom::uniform(*scc), born(*scc));
    return n == "s_cbranch_scc1" ? set : b.not_(set);
  }

  // What a lane knows on entering each block, to a fixpoint. A loop header
  // forgets what the back edge says about atoms the loop redefines.
  std::expected<std::vector<Bool>, ShaderError> paths() {
    std::vector<Bool> cond(p.blocks.size(), kFalse);
    if (!order.empty()) cond[order[0]] = kTrue;
    for (usize round = 0; round < kMaxRounds; ++round) {
      bool changed = false;
      for (usize i = 1; i < order.size(); ++i) {
        const usize s = order[i];
        Bool c = kFalse;
        for (usize k = 0; k < incoming[s].size(); ++k) {
          const auto [q, taken] = incoming[s][k];
          Bool e = edge(cond[q], q, taken);
          if (i <= index[q]) {
            BoolMap memo;
            e = b.forget(e, i, memo);
          }
          c = b.or_(c, e);
        }
        if (c != cond[s]) {
          cond[s] = c;
          changed = true;
        }
      }
      if (b.overflow_) return std::unexpected(kTooLarge);
      if (!changed) return cond;
    }
    return std::unexpected(ShaderError::isa(0, "lane conditions do not settle"));
  }
};

}  // namespace detail

std::expected<Structured, ShaderError> structure(const Program& program) { return structure_wide(program, {}); }

std::expected<Structured, ShaderError> structure_wide(const Program& program, const std::set<usize>& wide) {
  trace::record_rule(trace::RuleId::P4_StructureBdd);
  detail::Lanes l(program);
  if (const auto ok = l.init(); !ok) return std::unexpected(ok.error());
  l.wide = wide;
  for (;;) {
    const detail::Execs execs = l.masks_in_order();
    const auto cond = l.paths();
    if (!cond) return std::unexpected(cond.error());
    auto [wrong, new_derived] = l.check_joins(*cond);
    if (l.b.overflowed()) return std::unexpected(kTooLarge);
    if (wrong.empty() && new_derived.empty()) return l.finish(execs, *cond);
    l.unresolved.insert(wrong.begin(), wrong.end());
    l.derived_phis.insert(new_derived.begin(), new_derived.end());
    l.reset();
  }
}

}  // namespace larp::shader::structure

// host.rs's Deferred and a list's deferral (host_defer.cpp, gpu-host-9b1): a range is refreshed once until a title copy
// or work intervenes, an exact refresh apart from a plain one; an object is kept once; a host copy is held once until
// the clear; the clear lets go of the steps before the uploads, and a container grown past kKeepBytes starts empty. On
// stand-ins; every table is put back.
#include "larp/gpu/host_defer.h"

#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "check.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_scratch.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Box {
  int id;
  int refs;
};
std::string g_said;
Box* box(void* p) { return static_cast<Box*>(p); }
void let_go(Box* b) {
  b->refs -= 1;
  if (b->refs == 0) g_said += std::format(" free{}", b->id);
}

struct Token {
  int id;
  explicit Token(int i) : id(i) {}
  Token(Token&& o) noexcept : id(std::exchange(o.id, 0)) {}
  Token(const Token&) = delete;
  ~Token() {
    if (id != 0) g_said += std::format(" drop{}", id);
  }
};

void install() {
  g_said.clear();
  ho::ScratchCalls c;
  c.add_ref = [](ID3D12Resource* r) { box(r)->refs += 1; };
  c.release = [](ID3D12Resource* r) { let_go(box(r)); };
  ho::set_scratch_calls(c);
  ho::DeferCalls d;
  d.add_ref = [](IUnknown* o) { box(o)->refs += 1; };
  d.release = [](IUnknown* o) { let_go(box(o)); };
  ho::set_defer_calls(d);
}
void restore() {
  ho::set_scratch_calls(ho::ScratchCalls{});
  ho::set_defer_calls(ho::DeferCalls{});
}

// A host copy by address alone (never dereferenced), alive while `owner` is.
std::shared_ptr<sh::Shadow> copy_at(const std::shared_ptr<int>& owner, usize at) {
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(at));
}

usize steps(const ls::HostList& l) {
  std::lock_guard lock(l.deferred_mu);
  return l.deferred.copies.size();
}

}  // namespace

TEST(gpu_host_defer_refresh_once_until_a_copy) {
  install();
  const auto owner = std::make_shared<int>(0);
  const auto c = copy_at(owner, 0x4000);
  {
    ls::HostList l;
    l.defer_refresh(c, 0x100, 0x40, 1);
    l.defer_refresh(c, 0x100, 0x40, 2);
    CK(steps(l) == 1 && l.refresh_key().second == 0);
    // Another length or copy is another range.
    l.defer_refresh(c, 0x100, 0x80, 3);
    CK(steps(l) == 2);
    // A title copy ends the refreshes so far: the same range is refreshed again.
    l.defer_copy(reinterpret_cast<u8*>(usize{0x1000}), reinterpret_cast<const u8*>(usize{0x2000}), 16,
                 ls::StepFrom::CopyRegion);
    CK(l.refresh_key().second == 1);
    l.defer_refresh(c, 0x100, 0x40, 4);
    CK(steps(l) == 4);
    // As does work that may write title memory, but not work on host memory.
    l.defer_host([] {});
    l.defer_refresh(c, 0x100, 0x40, 5);
    CK(steps(l) == 5);
    l.defer([] {});
    l.defer_refresh(c, 0x100, 0x40, 6);
    CK(steps(l) == 7 && l.refresh_key().second == 2);
    // The steps hold the copy until the clear.
    CK(owner.use_count() == 2 + 4);
    l.release();
    CK(steps(l) == 0 && owner.use_count() == 2);
  }
  restore();
}

TEST(gpu_host_defer_exact_apart_from_refresh) {
  install();
  const auto owner = std::make_shared<int>(0);
  const auto c = copy_at(owner, 0x4000);
  ls::HostList l;
  l.defer_refresh(c, 0x200, 0x40, 0);
  l.defer_exact(c, 0x200, 0x40, 0);
  l.defer_exact(c, 0x200, 0x40, 0);
  l.defer_refresh(c, 0x200, 0x40, 0);
  CK(steps(l) == 2);
  {
    std::lock_guard lock(l.deferred_mu);
    CK(l.deferred.copies[0].kind == ho::Step::Kind::Refresh && l.deferred.copies[1].kind == ho::Step::Kind::Exact);
    CK(l.deferred.copies[1].src == 0x200 && l.deferred.copies[1].len == 0x40);
  }
  // A shaders' write is noted at each ask.
  l.defer_gpu_write(c, 0x200, 0x40);
  l.defer_gpu_write(c, 0x200, 0x40);
  CK(steps(l) == 4);
  l.release();
  restore();
}

TEST(gpu_host_defer_keep_once) {
  install();
  Box o{1, 1};
  {
    ls::HostList l;
    l.keep(reinterpret_cast<IUnknown*>(&o));
    l.keep(reinterpret_cast<IUnknown*>(&o));
    CK(o.refs == 2);
    // keep's ids are first's.
    CK(!l.first(reinterpret_cast<usize>(&o)) && l.first(7) && !l.first(7));
    CK(!l.deferred_empty());
    l.release();
    CK(o.refs == 1 && g_said.empty() && l.deferred_empty());
    l.keep(reinterpret_cast<IUnknown*>(&o));
    CK(o.refs == 2);
  }
  // The list's drop lets go too.
  CK(o.refs == 1);
  restore();
}

TEST(gpu_host_defer_hold_copy_once_until_clear) {
  install();
  const auto owner = std::make_shared<int>(0);
  const auto c = copy_at(owner, 0x4000);
  const auto d = copy_at(owner, 0x4200);  // the same place in held_lately as c
  ls::HostList l;
  CK(!l.holds_copy_lately(nullptr) && !l.holds_copy_lately(c.get()));
  CK(l.hold_copy(c));
  CK(l.holds_copy_lately(c.get()));
  CK(!l.hold_copy(c));  // at its place in held_lately
  CK(l.hold_copy(d));
  CK(!l.holds_copy_lately(c.get()) && l.holds_copy_lately(d.get()));
  CK(!l.hold_copy(c));  // its place taken by d: from the map
  CK(l.holds_copy_lately(c.get()) && !l.holds_copy_lately(d.get()));
  CK(owner.use_count() == 3 + 2);
  l.release();
  CK(!l.holds_copy_lately(c.get()) && !l.holds_copy_lately(d.get()));
  CK(owner.use_count() == 3);
  CK(l.hold_copy(c));
  l.release();
  restore();
}

TEST(gpu_host_defer_clear_steps_before_uploads) {
  install();
  Box up{2, 1};
  Box back{3, 1};
  {
    ls::HostList l;
    l.defer_host([t = Token(1)] {});
    {
      std::lock_guard lock(l.deferred_mu);
      l.deferred.hold_upload(reinterpret_cast<ID3D12Resource*>(&up), 100);
    }
    l.hold(std::make_shared<Token>(2));
    l.defer_read_back(reinterpret_cast<ID3D12Resource*>(&back), nullptr, {4, 4, 4});
    l.defer_host([t = Token(4)] {});
    CK(ho::report_counters().alive[7].load() >= 100);
    l.release();
    // In the Rust's field order: the steps (in theirs), the uploads, what is held, the read backs.
    CK(g_said == " drop1 drop4 free2 drop2 free3");
  }
  restore();
}

TEST(gpu_host_defer_aligned_refresh_reuse) {
  install();
  ls::HostList l;
  auto& refreshed = l.deferred.refreshed;
  for (usize i = 0; i < 1024; ++i) {
    const ho::RefreshKey k{0x10000, 0x400000 + i * 4096, 4096};
    CK(refreshed.try_emplace(k, u8{1}).second);
    CK(!refreshed.try_emplace(k, u8{2}).second);
  }
  CK(refreshed.size() == 1024 && refreshed.capacity() == 2048);
  for (usize i = 0; i < 1024; ++i) {
    const u8* value = refreshed.find(ho::RefreshKey{0x10000, 0x400000 + i * 4096, 4096});
    CK(value && *value == 1);
  }
  // A 16-byte entry alone would fit exactly. The probe bytes put it over.
  l.deferred.kept_ids.reserve(8192);
  l.named.reserve(ho::kKeepBytes / sizeof(decltype(l.named)::Entry) + 1);
  l.release();
  CK(l.named.capacity() == 0 && l.deferred.kept_ids.capacity() == 0);
  CK(refreshed.empty() && refreshed.capacity() == 2048);
  CK(refreshed.try_emplace(ho::RefreshKey{0x10000, 0x400000, 4096}, u8{2}).second);
  l.release();
  CK(refreshed.empty());
  restore();
}

TEST(gpu_host_defer_clear_keeps_capacity_up_to_keep_bytes) {
  install();
  ls::HostList l;
  l.end_at_write();
  for (usize i = 0; i < 64; ++i) (void)l.first_use(i);
  {
    std::lock_guard lock(l.deferred_mu);
    l.deferred.writes.resize(8);
    l.deferred.held.reserve(ho::kKeepBytes / sizeof(std::shared_ptr<void>) + 1);
  }
  CK(l.ends_at_write());
  l.release();
  {
    std::lock_guard lock(l.deferred_mu);
    CK(l.deferred.writes.empty() && l.deferred.writes.capacity() >= 8);
    CK(l.deferred.held.capacity() == 0);
    CK(l.deferred.textures.empty() && !l.deferred.ends_at_write);
  }
  restore();
}

TEST(gpu_host_defer_hold_copies_batches_and_deduplicates) {
  install();
  const auto owner = std::make_shared<int>(0);
  const auto a = copy_at(owner, 0x4000);
  const auto b = copy_at(owner, 0x4040);
  const auto c = copy_at(owner, 0x4080);
  const std::shared_ptr<sh::Shadow> empty;
  const std::array<const std::shared_ptr<sh::Shadow>*, 6> batch{&a, nullptr, &b, &empty, &a, &c};
  ls::HostList l;
  l.hold_copies(batch);
  {
    std::lock_guard lock(l.deferred_mu);
    CK(l.deferred.copies_held.size() == 3u);
    CK(l.deferred.copies_held.contains(reinterpret_cast<usize>(a.get())));
    CK(l.deferred.copies_held.contains(reinterpret_cast<usize>(b.get())));
    CK(l.deferred.copies_held.contains(reinterpret_cast<usize>(c.get())));
  }
  CK(owner.use_count() == 4 + 3);
  CK(l.holds_copy_lately(a.get()) && l.holds_copy_lately(b.get()) && l.holds_copy_lately(c.get()));
  CK(!l.hold_copy(a) && !l.hold_copy(b) && !l.hold_copy(c));
  l.release();
  CK(owner.use_count() == 4);
  CK(l.deferred_empty());
  restore();
}

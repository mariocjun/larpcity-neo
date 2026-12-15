// host.rs's Deferred and HostList's deferral (gpu-host-9b1): see host_defer.h.
#include "larp/gpu/host_defer.h"

#include <atomic>
#include <mutex>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_scratch.h"

namespace larp::gpu::host {

void real_add_ref_unknown(IUnknown* object);
void real_release_unknown(IUnknown* object);

namespace {

std::atomic<const DeferCalls*> g_calls{nullptr};

std::array<std::atomic<u64>, 8>& alive() { return report_counters().alive; }

// Reuse for a vector: its elements go in their order; the capacity is kept unless its bytes pass kKeepBytes.
template <class T>
void reuse(std::vector<T>& v) {
  std::vector<T> gone;
  gone.swap(v);
  for (T& e : gone) {
    T dead = std::move(e);
    (void)dead;
  }
  if (gone.capacity() > kKeepBytes / sizeof(T)) return;
  gone.clear();
  v.swap(gone);
}

// Reuse for a vector of references: each released in order, then as reuse.
template <class T, class F>
void reuse_released(std::vector<T>& v, F release) {
  std::vector<T> gone;
  gone.swap(v);
  for (const T& e : gone) release(e);
  if (gone.capacity() > kKeepBytes / sizeof(T)) return;
  gone.clear();
  v.swap(gone);
}

}  // namespace

DeferCalls real_defer_calls() noexcept {
  DeferCalls c;
  c.add_ref = real_add_ref_unknown;
  c.release = real_release_unknown;
  return c;
}

const DeferCalls& defer_calls() noexcept {
  if (const DeferCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const DeferCalls real = real_defer_calls();
  return real;
}

void set_defer_calls(const DeferCalls& c) noexcept {
  DeferCalls merged = real_defer_calls();
  if (c.add_ref != nullptr) merged.add_ref = c.add_ref;
  if (c.release != nullptr) merged.release = c.release;
  // The tables set stay for the process (a few per test run).
  g_calls.store(new DeferCalls(merged), std::memory_order_release);
}

Deferred::~Deferred() { clear(); }

void Deferred::hold_upload(ID3D12Resource* buffer, u64 size) {
  alive()[6].fetch_add(1, std::memory_order_relaxed);
  alive()[7].fetch_add(size, std::memory_order_relaxed);
  upload_bytes += size;
  uploads.push_back(buffer);
}

void Deferred::clear() {
  alive()[6].fetch_sub(uploads.size(), std::memory_order_relaxed);
  alive()[7].fetch_sub(upload_bytes, std::memory_order_relaxed);
  const ScratchCalls& sc = scratch_calls();
  const DeferCalls& dc = defer_calls();
  reuse(copies);
  reuse_released(uploads, [&](ID3D12Resource* b) { sc.release(b); });
  upload_bytes = 0;
  reuse_released(kept, [&](IUnknown* o) { dc.release(o); });
  kept_ids.clear_bounded(kKeepBytes);
  copies_held.clear_bounded(kKeepBytes);
  reuse(held);
  refreshed.clear_bounded(kKeepBytes);
  textures.clear_bounded(kKeepBytes);
  reuse(writes);
  reuse_released(backs, [&](const host::Back& b) { sc.release(b.buffer); });
  wrote.clear_bounded(kKeepBytes);
  reuse(other_texture_writes);
  reuse(texture_backs);
  reuse(readbacks);
  reuse(readback_backs);
  budget_zeroed = false;
  indirect_used = 0;
  reuse(open_uses);
  at_close.reuse();
  ends_at_write = false;
}

bool Deferred::empty() const noexcept {
  return copies.empty() && uploads.empty() && kept.empty() && copies_held.empty() && held.empty() &&
         textures.empty() && writes.empty() && backs.empty() && at_close.is_empty();
}

}  // namespace larp::gpu::host

namespace larp::gpu::list {

namespace {
void push(std::vector<host::Step>& to, host::Step::Kind kind, usize dst, usize src, usize len) {
  host::Step s;
  s.kind = kind;
  s.dst = dst;
  s.src = src;
  s.len = len;
  to.push_back(std::move(s));
}
}  // namespace

void HostList::defer_copy(u8* dst, const u8* src, usize len, StepFrom from) const {
  OwnerLock lock(deferred_mu);
  push(deferred.copies, host::Step::Kind::Copy, reinterpret_cast<usize>(dst), reinterpret_cast<usize>(src), len);
  deferred.copies.back().from = from;
  deferred.refreshed.clear();
  refresh_epoch_.fetch_add(1, std::memory_order_relaxed);
}

void HostList::defer_refresh(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len, u32 ask) const {
  OwnerLock lock(deferred_mu);
  const host::RefreshKey key{reinterpret_cast<usize>(copy.get()), address, len};
  if (deferred.refreshed.try_emplace(key, u8{1}).second) {
    push(deferred.copies, host::Step::Kind::Refresh, 0, address, len);
    deferred.copies.back().copy = copy;
    deferred.copies.back().ask = ask;
  }
}

void HostList::defer_exact(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len, u32 ask) const {
  OwnerLock lock(deferred_mu);
  // Apart from a plain refresh of the same range.
  const host::RefreshKey key{reinterpret_cast<usize>(copy.get()), address, len | usize{1} << 63};
  if (deferred.refreshed.try_emplace(key, u8{1}).second) {
    push(deferred.copies, host::Step::Kind::Exact, 0, address, len);
    deferred.copies.back().copy = copy;
    deferred.copies.back().ask = ask;
  }
}

void HostList::defer_gpu_write(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len) const {
  OwnerLock lock(deferred_mu);
  push(deferred.copies, host::Step::Kind::GpuWrite, 0, address, len);
  deferred.copies.back().copy = copy;
}

void HostList::defer_read_back(ID3D12Resource* buffer, u8* dst, std::array<usize, 3> rows) const {
  OwnerLock lock(deferred_mu);
  deferred.backs.push_back(host::Back{buffer, reinterpret_cast<usize>(dst), rows});
}

std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> HostList::wrote() const {
  std::lock_guard lock(deferred_mu);
  std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> out;
  out.reserve(deferred.wrote.size());
  deferred.wrote.for_each([&](const usize& k, const std::shared_ptr<resource::HostTexture>& v) { out.emplace_back(k, v); });
  return out;
}

std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> HostList::wrote_for_copyback() const {
  std::lock_guard lock(deferred_mu);
  std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> result;
  result.reserve(deferred.wrote.size() + deferred.other_texture_writes.size());
  deferred.wrote.for_each(
      [&](const usize& key, const std::shared_ptr<resource::HostTexture>& source) { result.emplace_back(key, source); });
  for (const auto& [key, source] : deferred.other_texture_writes) {
    if (auto live = source.lock()) result.emplace_back(key, std::move(live));
  }
  return result;
}

void HostList::note_wrote(usize resource, const std::shared_ptr<resource::HostTexture>& copy) const {
  OwnerLock lock(deferred_mu);
  const auto [entry, inserted] = deferred.wrote.try_emplace(resource, copy);
  if (inserted || !copy || *entry == copy) return;
  // An older write may come again, so keeping only the last is insufficient.
  for (const auto& [key, source] : deferred.other_texture_writes) {
    if (key == resource && source.lock() == copy) return;
  }
  deferred.other_texture_writes.emplace_back(resource, copy);
}

void HostList::defer_write(u8* dst, queue::Written what, usize bytes) const {
  OwnerLock lock(deferred_mu);
  deferred.writes.push_back(host::DeferredWrite{reinterpret_cast<usize>(dst), what, bytes});
}

void HostList::end_at_write() const {
  OwnerLock lock(deferred_mu);
  deferred.ends_at_write = true;
}

bool HostList::ends_at_write() const {
  std::lock_guard lock(deferred_mu);
  return deferred.ends_at_write;
}

bool HostList::note_open_use(const std::shared_ptr<bufobj::Object>& object) const {
  OwnerLock lock(deferred_mu);
  for (const auto& o : deferred.open_uses) {
    if (o.get() == object.get()) return false;
  }
  deferred.open_uses.push_back(object);
  return true;
}

std::vector<std::shared_ptr<bufobj::Object>> HostList::take_open_uses() const {
  std::lock_guard lock(deferred_mu);
  return std::exchange(deferred.open_uses, {});
}

bool HostList::hold_copy(const std::shared_ptr<shadow::Shadow>& copy) const {
  const usize at = reinterpret_cast<usize>(copy.get());
  // (A copy is its own line of memory at least: the bits above 6.)
  std::atomic<usize>& lately = held_lately[(at >> 6) % kHeldLately];
  if (lately.load(std::memory_order_relaxed) == at) return false;
  OwnerLock lock(deferred_mu);
  const bool first = deferred.copies_held.try_emplace(at, copy).second;
  lately.store(at, std::memory_order_relaxed);
  return first;
}

void HostList::hold_copies(std::span<const std::shared_ptr<shadow::Shadow>* const> copies) const {
  if (copies.empty()) return;
  OwnerLock lock(deferred_mu);
  deferred.copies_held.reserve(deferred.copies_held.size() + copies.size());
  for (const std::shared_ptr<shadow::Shadow>* entry : copies) {
    if (entry == nullptr || *entry == nullptr) continue;
    const usize at = reinterpret_cast<usize>(entry->get());
    deferred.copies_held.try_emplace(at, *entry);
    held_lately[(at >> 6) % kHeldLately].store(at, std::memory_order_relaxed);
  }
}

void HostList::keep(IUnknown* object) const {
  OwnerLock lock(deferred_mu);
  // Once per list: a pipeline and its root signature are named at every change of pipeline, and one hold keeps them.
  if (deferred.kept_ids.try_emplace(reinterpret_cast<usize>(object), u8{1}).second) {
    host::defer_calls().add_ref(object);
    deferred.kept.push_back(object);
  }
}

bool HostList::first(usize id) const {
  OwnerLock lock(deferred_mu);
  return deferred.kept_ids.try_emplace(id, u8{1}).second;
}

void HostList::hold(std::shared_ptr<void> thing) const {
  std::lock_guard lock(deferred_mu);
  deferred.held.push_back(std::move(thing));
}

bool HostList::first_use(usize key) const {
  std::lock_guard lock(deferred_mu);
  return deferred.textures.try_emplace(key, u8{1}).second;
}

void HostList::defer(std::move_only_function<void()> work) const {
  std::lock_guard lock(deferred_mu);
  push(deferred.copies, host::Step::Kind::Run, 0, 0, 0);
  deferred.copies.back().work = std::move(work);
  deferred.refreshed.clear();
  refresh_epoch_.fetch_add(1, std::memory_order_relaxed);
}

void HostList::defer_host(std::move_only_function<void()> work) const {
  std::lock_guard lock(deferred_mu);
  push(deferred.copies, host::Step::Kind::Host, 0, 0, 0);
  deferred.copies.back().work = std::move(work);
}

void HostList::defer_host_read(const u8* src, usize len, std::move_only_function<void()> work) const {
  std::lock_guard lock(deferred_mu);
  push(deferred.copies, host::Step::Kind::HostRead, 0, reinterpret_cast<usize>(src), len);
  deferred.copies.back().work = std::move(work);
}

bool HostList::deferred_empty() const {
  std::lock_guard lock(deferred_mu);
  return deferred.empty();
}

}  // namespace larp::gpu::list

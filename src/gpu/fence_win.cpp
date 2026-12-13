#include "larp/gpu/fence.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/prof.h"

namespace larp::gpu::fence {
namespace {

struct Fence {
  object::Object header;
  // Titles also read it straight from memory, at the fence's GPU address.
  std::atomic<u64> value;
  u32 flags;
  // Events to set once the value reaches theirs.
  std::mutex mu;
  std::vector<std::pair<u64, HANDLE>> waiters;
  // Notified whenever `set` publishes a value, so the blocking callers of
  // SetEventOnCompletion (no event) wake with no signal lost.
  std::condition_variable changed;
  // Those callers inside the wait on `changed`, for tests to tell when one has
  // blocked. Changed only while holding `mu`.
  std::atomic<usize> blocked{0};
};
static_assert(std::atomic<u64>::is_always_lock_free && sizeof(std::atomic<u64>) == sizeof(u64));

Fence& fence_of(This self) { return *reinterpret_cast<Fence*>(const_cast<object::Object*>(self)); }

std::atomic<bool (*)()> g_late{nullptr};
std::atomic<void (*)()> g_settle{nullptr}, g_release_held{nullptr};
std::atomic<void (*)(uptr, u64)> g_reached{nullptr};

Hresult query(This self, const Iid* iid, This* out) {
  return object::answer(object::kFence, iid, object::is(iid, kFenceIids) ? self : nullptr, out);
}
u32 release(This self) { return object::release_owned<Fence>(self); }

// The title's call: the value.
u64 completed(This self) {
  LARP_ZONE_FINE("fence: completed value");
  return fence_of(self).value.load(std::memory_order_acquire);
}

// Blocks until the value reaches `value` (SetEventOnCompletion with no
// event). `settle` is called once, without `mu`, when the value is not
// reached yet; the wait on `changed` is under `mu`, so no signal of `set` is
// lost between the look and the wait.
template <class Settle>
Hresult wait_null_event_with(Fence& f, u64 value, Settle&& settle) {
  if (f.value.load(std::memory_order_acquire) >= value) return object::kOk;
  settle();
  std::unique_lock lock(f.mu);
  f.blocked.fetch_add(1, std::memory_order_relaxed);
  f.changed.wait(lock, [&] { return f.value.load(std::memory_order_acquire) >= value; });
  f.blocked.fetch_sub(1, std::memory_order_relaxed);
  return object::kOk;
}

Hresult set_event_on_completion(This self, u64 value, HANDLE event) {
  LARP_ZONE("fence: SetEventOnCompletion");
  Fence& f = fence_of(self);
  if (event == nullptr) {
    return wait_null_event_with(f, value, [] {
      // With submissions sent to the card and not waited for, the signal may
      // be behind them: they are settled, with `mu` not held, before blocking.
      const auto late = g_late.load(std::memory_order_acquire);
      const auto settle = g_settle.load(std::memory_order_acquire);
      if (late != nullptr && late() && settle != nullptr) settle();
    });
  }
  std::lock_guard lock(f.mu);
  if (f.value.load(std::memory_order_acquire) >= value) {
    SetEvent(event);
    return object::kOk;
  }
  f.waiters.emplace_back(value, event);
  return object::kOk;
}

u32 creation_flags(This self) { return fence_of(self).flags; }

// Where the value lives (GPU addresses are CPU addresses).
u64 gpu_address(This self) { return reinterpret_cast<u64>(&fence_of(self).value); }

template <class F>
object::Fn fn(F f) {
  return reinterpret_cast<object::Fn>(f);
}

// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console one among them).
const auto kFunctions = [] {
  auto f = object::d3d12_object(object::missing_table<object::kFence, 24>());
  f[0] = fn(&query);
  f[2] = fn(&release);
  f[7] = fn(&object::parent_device);       // 0x38
  f[8] = fn(&completed);                   // 0x40
  f[9] = fn(&set_event_on_completion);     // 0x48
  f[10] = fn(&signal);                     // 0x50
  f[11] = fn(&creation_flags);             // 0x58
  f[12] = fn(&gpu_address);                // 0x60
  return f;
}();

}  // namespace

void set_fence_hooks(const FenceHooks& h) noexcept {
  g_late.store(h.host_late, std::memory_order_release);
  g_settle.store(h.host_settle_for_fence, std::memory_order_release);
  g_reached.store(h.reached, std::memory_order_release);
  g_release_held.store(h.queue_release_held, std::memory_order_release);
}

FenceHooks fence_hooks() noexcept {
  return {g_late.load(std::memory_order_acquire), g_settle.load(std::memory_order_acquire),
          g_reached.load(std::memory_order_acquire), g_release_held.load(std::memory_order_acquire)};
}

Hresult create(This, u64 initial, u32 flags, const Iid* iid, This* out) {
  LARP_LOG(Debug, "gpu", "fence: made", log_arg("initial", initial), log_arg("flags", flags));
  auto* f = new Fence{object::Object(kFunctions.data()), initial, flags, {}, {}, {}, {}};
  return object::hand_out(object::kFence, f, iid, kFenceIids, out);
}

u64 value(This self) { return fence_of(self).value.load(std::memory_order_acquire); }

void set(This self, u64 v) {
  Fence& f = fence_of(self);
  {
    std::lock_guard lock(f.mu);
    f.value.store(v, std::memory_order_release);
    ::WakeByAddressAll(&f.value);
    if (const auto reached = g_reached.load(std::memory_order_acquire)) reached(reinterpret_cast<uptr>(self), v);
    std::erase_if(f.waiters, [&](const std::pair<u64, HANDLE>& w) {
      if (w.first > v) return false;
      SetEvent(w.second);
      return true;
    });
  }
  f.changed.notify_all();
}

FenceRef FenceRef::retain(This fence) {
  object::add_ref(fence);
  return FenceRef(fence);
}

void FenceRef::reset() noexcept {
  if (const This f = std::exchange(fence_, nullptr)) (void)object::release_owned<Fence>(f);
}

namespace detail {

usize blocked(This self) {
  Fence& f = fence_of(self);
  std::lock_guard lock(f.mu);
  return f.blocked.load(std::memory_order_relaxed);
}

Hresult wait_null_event_with(This self, u64 value, void (*settle)(void*), void* context) {
  return fence::wait_null_event_with(fence_of(self), value, [&] { settle(context); });
}

}  // namespace detail

Hresult signal(This self, u64 v) {
  set(self, v);
  // A queue may have waited for it: what it held runs now.
  if (const auto held = g_release_held.load(std::memory_order_acquire)) held();
  return object::kOk;
}

}  // namespace larp::gpu::fence

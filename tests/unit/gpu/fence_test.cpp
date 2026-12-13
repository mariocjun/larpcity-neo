// Fences and command signatures through the device's table.
#include <windows.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "check.h"
#include "larp/gpu/device.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/signature.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace fe = larp::gpu::fence;
namespace sg = larp::gpu::signature;

namespace {
template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}
bool signaled(HANDLE e) { return WaitForSingleObject(e, 0) == WAIT_OBJECT_0; }
std::atomic<int> g_held{0}, g_settled{0};
std::atomic<u64> g_reached{0};
ob::This g_settle_fence = nullptr;
}  // namespace

TEST(gpu_fence_values_events_and_signals) {
  const ob::This dev = gpu::device::device();
  using Create = ob::Hresult (*)(ob::This, u64, u32, const ob::Iid*, ob::This*);
  ob::This f = nullptr;
  CHECK(at<Create>(dev, 36)(dev, 5, 3, &fe::kFenceIids[0], &f) == ob::kOk);
  REQUIRE(f != nullptr);
  fe::FenceHooks hooks;
  hooks.queue_release_held = [] { g_held.fetch_add(1); };
  hooks.reached = [](uptr, u64 v) { g_reached.store(v); };
  fe::set_fence_hooks(hooks);
  const auto completed = at<u64 (*)(ob::This)>(f, 8);
  const auto on_completion = at<ob::Hresult (*)(ob::This, u64, HANDLE)>(f, 9);
  const auto signal = at<ob::Hresult (*)(ob::This, u64)>(f, 10);
  CHECK(completed(f) == 5 && at<u32 (*)(ob::This)>(f, 11)(f) == 3);
  // The GPU address is where the value lives: titles read it there.
  CHECK(*reinterpret_cast<const u64*>(at<u64 (*)(ob::This)>(f, 12)(f)) == 5);
  // Already reached: set at once.
  const HANDLE now = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  CHECK(on_completion(f, 4, now) == ob::kOk && signaled(now));
  // Later values: set when a signal reaches them, in any order.
  const HANDLE at7 = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  const HANDLE at9 = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  CHECK(on_completion(f, 9, at9) == ob::kOk && on_completion(f, 7, at7) == ob::kOk);
  CHECK(!signaled(at7) && !signaled(at9));
  CHECK(signal(f, 8) == ob::kOk);
  CHECK(signaled(at7) && !signaled(at9) && completed(f) == 8 && g_reached == 8 && g_held == 1);
  fe::set(f, 9);  // the layer's own move: no queue release
  CHECK(signaled(at9) && fe::value(f) == 9 && g_held == 1);
  // A blocking wait (no event) for a value reached returns at once, settling
  // nothing; for one not reached the host's late submissions are settled
  // first (here they reach it).
  g_settle_fence = f;
  hooks.host_late = [] { return true; };
  hooks.host_settle_for_fence = [] {
    g_settled.fetch_add(1);
    fe::set(g_settle_fence, 10);
  };
  fe::set_fence_hooks(hooks);
  CHECK(on_completion(f, 9, nullptr) == ob::kOk && on_completion(f, 3, nullptr) == ob::kOk && g_settled == 0);
  CHECK(on_completion(f, 10, nullptr) == ob::kOk && g_settled == 1);
  fe::set_fence_hooks({});
  // A reference of ours keeps the fence past the title's last release.
  {
    const fe::FenceRef kept = fe::FenceRef::retain(f);
    CHECK(kept.as_this() == f && kept.addr() == reinterpret_cast<uptr>(f));
    ob::add_ref(f);
    CHECK(at<u32 (*)(ob::This)>(f, 2)(f) == 2);
    fe::FenceRef moved;
    CHECK(!moved);
  }
  // Queries and release.
  ob::This same = nullptr;
  CHECK(at<ob::Hresult (*)(ob::This, const ob::Iid*, ob::This*)>(f, 0)(f, &gpu::kPageableIids[1], &same) == ob::kOk);
  CHECK(at<u32 (*)(ob::This)>(f, 2)(f) == 1 && at<u32 (*)(ob::This)>(f, 2)(f) == 0);
  for (const HANDLE h : {now, at7, at9}) CloseHandle(h);
}

namespace {
// How long a waiter may take to return once its value is reached before the
// test calls it hung (fence.rs's HANG_GUARD; only a guard against a hang).
constexpr auto kHangGuard = std::chrono::seconds(120);

ob::This new_fence(u64 initial) {
  ob::This f = nullptr;
  CHECK(fe::create(nullptr, initial, 0, &fe::kFenceIids[0], &f) == ob::kOk);
  return f;
}

// Waits until exactly `count` callers with no event are blocked in the wait.
bool wait_until_blocked(ob::This f, usize count) {
  const auto start = std::chrono::steady_clock::now();
  while (fe::detail::blocked(f) != count) {
    if (std::chrono::steady_clock::now() - start > kHangGuard) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// A thread blocked in SetEventOnCompletion(target, null).
struct Waiter {
  std::atomic<int> returned{0};  // 0 not yet, 1 with S_OK, 2 with anything else
  std::thread thread;
  Waiter(ob::This f, u64 target)
      : thread([this, f, target] {
          const auto on_completion = at<ob::Hresult (*)(ob::This, u64, HANDLE)>(f, 9);
          returned.store(on_completion(f, target, nullptr) == ob::kOk ? 1 : 2);
        }) {}
  ~Waiter() { thread.join(); }
  [[nodiscard]] bool blocked() const { return returned.load() == 0; }
  [[nodiscard]] bool returns_ok() {
    const auto start = std::chrono::steady_clock::now();
    while (returned.load() == 0) {
      if (std::chrono::steady_clock::now() - start > kHangGuard) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return returned.load() == 1;
  }
};
// Time for a waiter woken too early to return, before `blocked()` is asked.
void short_while() { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
}  // namespace

// fence.rs's null_event_blocks_until_set_reaches_target_value and
// null_event_wakes_multiple_waiters_at_their_respective_thresholds.
TEST(gpu_fence_null_event_blocks_until_reached) {
  const ob::This f = new_fence(0);
  REQUIRE(f != nullptr);
  {
    Waiter w(f, 5);
    REQUIRE(wait_until_blocked(f, 1));
    // A value below the target does not wake it.
    fe::set(f, 3);
    short_while();
    CHECK(w.blocked());
    fe::set(f, 5);
    CHECK(w.returns_ok());
  }
  {
    Waiter w8(f, 8), w10a(f, 10), w10b(f, 10);
    REQUIRE(wait_until_blocked(f, 3));
    fe::set(f, 8);
    CHECK(w8.returns_ok());
    short_while();
    CHECK(w10a.blocked() && w10b.blocked());
    fe::set(f, 10);
    CHECK(w10a.returns_ok() && w10b.returns_ok());
  }
  CHECK(fe::detail::blocked(f) == 0);
  CHECK(at<u32 (*)(ob::This)>(f, 2)(f) == 0);
}

// fence.rs's null_event_does_not_lose_signal_between_initial_check_and_wait:
// the settling runs without the fence's lock (a `set` inside it neither
// deadlocks nor is lost), and a signal racing the waiter into its wait wakes it.
TEST(gpu_fence_null_event_loses_no_signal) {
  const ob::This f = new_fence(0);
  REQUIRE(f != nullptr);
  struct Ctx {
    ob::This fence;
    int calls;
  } ctx{f, 0};
  CHECK(fe::detail::wait_null_event_with(
            f, 7,
            [](void* c) {
              auto* x = static_cast<Ctx*>(c);
              ++x->calls;
              fe::set(x->fence, 7);
            },
            &ctx) == ob::kOk);
  CHECK(ctx.calls == 1);
  for (u64 round = 1; round <= 64; ++round) {
    const u64 target = 10 + round;
    std::thread signaller([f, target] { fe::set(f, target); });
    CHECK(fe::detail::wait_null_event_with(f, target, [](void*) { std::this_thread::yield(); }, nullptr) ==
          ob::kOk);
    signaller.join();
  }
  CHECK(at<u32 (*)(ob::This)>(f, 2)(f) == 0);
}

TEST(gpu_fence_set_wakes_wait_on_address_at_gpu_address) {
  const ob::This f = new_fence(0);
  REQUIRE(f != nullptr);
  const u64 gpu_addr = at<u64 (*)(ob::This)>(f, 12)(f);
  REQUIRE(gpu_addr != 0 && (gpu_addr & 7) == 0);

  std::atomic<bool> waiting{false};
  std::atomic<bool> woken_ok{false};
  std::atomic<long long> elapsed_ms{-1};

  std::thread waiter([&] {
    u64* const cell = reinterpret_cast<u64*>(static_cast<uptr>(gpu_addr));
    u64 observed = std::atomic_ref<u64>(*cell).load(std::memory_order_acquire);
    const auto t0 = std::chrono::steady_clock::now();
    waiting.store(true, std::memory_order_release);
    while (observed < 42) {
      if (!::WaitOnAddress(reinterpret_cast<volatile void*>(cell), &observed, sizeof(observed), 5000)) break;
      observed = std::atomic_ref<u64>(*cell).load(std::memory_order_acquire);
    }
    elapsed_ms.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(),
        std::memory_order_release);
    woken_ok.store(observed == 42, std::memory_order_release);
  });

  while (!waiting.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  short_while();
  fe::set(f, 42);
  waiter.join();

  CHECK(woken_ok.load(std::memory_order_acquire));
  CHECK(elapsed_ms.load(std::memory_order_acquire) < 1000);
  CHECK(at<u32 (*)(ob::This)>(f, 2)(f) == 0);
}

TEST(gpu_command_signature_keeps_its_layout) {
  const ob::This dev = gpu::device::device();
  using Create = ob::Hresult (*)(ob::This, const sg::Desc*, ob::This, const ob::Iid*, ob::This*);
  const std::array<u32, 4> args[2] = {{5, 0, 0, 0}, {1, 0, 0, 0}};  // root constants, then a draw
  const sg::Desc desc{32, 2, args, 0};
  ob::This s = nullptr;
  CHECK(at<Create>(dev, 41)(dev, &desc, nullptr, &sg::kSignatureIids[0], &s) == ob::kOk);
  const auto l = sg::layout(s);
  REQUIRE(l.has_value());
  CHECK(l->stride == 32 && l->arguments.size() == 2 && l->arguments[0][0] == 5 && l->arguments[1][0] == 1);
  CHECK(!sg::layout(nullptr));
  const sg::Desc bad{32, 1, nullptr, 0};
  CHECK(at<Create>(dev, 41)(dev, &bad, nullptr, &sg::kSignatureIids[0], &s) == ob::kInvalidArg);
  CHECK(at<Create>(dev, 41)(dev, nullptr, nullptr, &sg::kSignatureIids[0], &s) == ob::kInvalidArg);
  const sg::Desc none{16, 0, nullptr, 0};
  ob::This empty = nullptr;
  CHECK(at<Create>(dev, 41)(dev, &none, nullptr, &sg::kSignatureIids[3], &empty) == ob::kOk);
  CHECK(sg::layout(empty)->arguments.empty());
  CHECK(at<u32 (*)(ob::This)>(s, 2)(s) == 0 && at<u32 (*)(ob::This)>(empty, 2)(empty) == 0);
}

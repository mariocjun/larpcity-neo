// host.rs's landing of flights on the thread that lands them and the fetch of card copies' pieces after a submission
// (larp-gpu at 06c7b857, gpu-host-16b2; host.rs 9905-10171): Host::relay_land (what the flights' shaders wrote goes
// into title memory, the flights' ranges are done with, then in the line's order each flight's read-backs, writes and
// signals; the line's flights in the air said again) and Host::card_back (the pieces a compare flagged fetched with a
// wait for the card and merged into title memory); fill_relay_hooks() points host_land.h's LandCalls::relay_land and
// mips.h's MipsHooks::host_read_now at them (only host-21 calls it).
//
// Differences from the Rust: free functions taking the Host (host.h stays as it is), as host_relay.h's. Every call
// outside this file goes through a table: host_relay.h's RelayCalls (card_sent, shared_buffer, the allocator's and
// list's calls, ExecuteCommandLists, fail), host_relayback.h's RelayBackCalls (SetEventOnCompletion, wait_card, the
// clock, Shadow::opening) and `RelayLandCalls` for the rest. Host::signal (gpu-host-17), vmcalls::enter
// (Phase::RelayLand), Host::removal_data(&runs) and Host::log_messages (gpu-host-18) are RelayLandCalls entries left
// unset until host-21 points them at the Host's: signal answers an error (E_NOTIMPL), the phase and log_messages do
// nothing, removal_data says nothing. The flight's lists (Rust `lists[i].host()`) are the host lists of its
// queue::Taken (hosts, FlightCalls::hosts_of by default). Line::landed's time is the clock's (RelayBackCalls::now_us,
// microseconds of the steady clock). card_back reads the compare's dwords at `at` without a bounds check, as the Rust
// indexes them (the plan's dwords lie inside the results).
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayback.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::host {

// What relay_land and card_back call outside host_relayland.cpp besides RelayCalls and RelayBackCalls. Unset: the
// real ones (host_relayland_win.cpp), or for the Host methods of other steps the defaults above.
struct RelayLandCalls {
  // ---- Host methods of other steps (host-21 points them at the Host's) ----
  // Host::signal (17): submitted[queue] + 1 signalled on the queue's fence behind what was sent: the value.
  std::expected<u64, WinError> (*signal)(Host& host, std::array<u64, 2>& submitted, usize queue) = nullptr;
  // vmcalls::enter(Phase::RelayLand): `enter` true as relay_land begins, false as it ends.
  void (*phase)(bool enter) = nullptr;
  // Host::removal_data(&runs) (18).
  std::string (*removal_data)(Host& host, std::span<const list::HostList* const> runs) = nullptr;
  // Host::log_messages (18).
  void (*log_messages)(Host& host) = nullptr;
  // ---- the rest ----
  // device.GetDeviceRemovedReason().is_err().
  bool (*device_removed)(Host& host) = nullptr;
  // The host lists of a flight's lists, by index (FlightCalls::hosts_of).
  std::vector<const list::HostList*> (*hosts)(const queue::Taken& lists) = nullptr;
  // host_flights.h's say_flights, host_window.h's last_notes.
  void (*say_flights)(std::span<const Flight* const> flights, std::string_view what, usize noted, bool error) = nullptr;
  std::string (*last_notes)(std::span<const list::HostList* const> runs) = nullptr;
  // host_relayback.h's relay_card_back (16b1).
  void (*relay_card_back)(Host& host, std::span<const CardPlan* const> plans,
                          std::optional<RelayFetchList>& fetch) = nullptr;
  // host_late.h's relay_hand_back and read_backs, host_flights.h's release.
  void (*relay_hand_back)(std::span<const Declared> back) = nullptr;
  void (*read_backs)(const list::HostList& list) = nullptr;
  void (*release)(const Flight& flight) = nullptr;
  // cardzones::layers_landed and cardzones::landed.
  void (*layers_landed)(std::vector<cardzones::Layer>& layers, usize run, cardzones::Sending sent) = nullptr;
  void (*landed)(usize queue, const list::HostList& list, cardzones::Sending sent) = nullptr;
  // host_relay.h's card_done (16a).
  void (*card_done)(CardPlan plan) = nullptr;
  // Late::Write: what.write(at, bytes).
  void (*write)(const queue::Written& what, usize at, usize bytes) = nullptr;
  // host_flights.h's settle_late_signal.
  void (*settle_late_signal)(fence::FenceRef fence, u64 value) = nullptr;
  // host.rs's presents_landed(last) (host_report.h's presents_landed_at at now) and host_retire.h's bury.
  void (*presents_landed)(u64 last) = nullptr;
  void (*bury)(u64 last) = nullptr;
  // host_flights.h's in_air_changed (the line's lock held).
  void (*in_air_changed)(std::span<const shadow::Range> written,
                         std::span<const std::tuple<usize, usize, usize>> by_copy) = nullptr;
  // host_report.h's working (whether it worked) and stood (since `since`, now_us).
  bool (*working)(bool on) = nullptr;
  void (*stood)(u64 since) = nullptr;
  // Shadow::card_merge(at, gpu, title): the bytes put back.
  usize (*card_merge)(shadow::Shadow& copy, usize at, std::span<const u8> gpu, std::vector<u8>& title) = nullptr;
};

[[nodiscard]] const RelayLandCalls& relay_land_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one or the default).
void set_relay_land_calls(const RelayLandCalls& calls) noexcept;
[[nodiscard]] RelayLandCalls real_relay_land_calls() noexcept;

// Host::relay_land: with late, on the thread that lands flights: `items` are the first things of the line, flights the
// card has run and what follows them. What their shaders wrote goes into title memory (relay_card_back, then
// relay_hand_back of every flight's declared ranges, each range once); then every flight's ranges are done with;
// then, in the line's order, each flight's read-backs, its bottom-of-pipe writes and the fence signals behind it; the
// line's lists kept for the lander and what is in the air said again. A removed device fails (said with the flights).
void relay_land(Host& host, std::vector<Late> items, std::optional<RelayFetchList>& fetch, bool fence_removed = false);

// Host::card_back: after a submission ran, for copies in the card's memory: the pieces of the declared ranges the
// compare found differing (all of a range it did not compare) are fetched with one more wait for the card and merged
// into title memory. `submitted`: the last values signalled on the queues' fences (the fetch goes to the graphics
// queue). `seen`: the pieces (copy, lo, hi) fetched already since the card was last waited for.
void card_back(Host& host, const CardPlan& plan, std::array<u64, 2>& submitted,
               std::set<std::tuple<usize, usize, usize>>& seen);

// Points host_land.h's LandCalls::relay_land at relay_land on host() and mips.h's MipsHooks::host_read_now at
// read_now (16b1), keeping every other entry. Only host-21 calls it.
void fill_relay_hooks() noexcept;

}  // namespace larp::gpu::host

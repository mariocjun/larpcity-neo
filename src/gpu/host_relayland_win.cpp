// host_relayland.h's real entries (RelayLandCalls) and fill_relay_hooks(): the Host methods of other steps answer
// their defaults until host-21 points them at the Host's.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayland.h"

#include <algorithm>
#include <winerror.h>

#include "larp/gpu/host_device.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::host {

namespace {

// The report's clock (ReportHooks::now; unset: now_us).
u64 report_now() {
  const ReportHooks& h = report_hooks();
  return h.now != nullptr ? h.now() : now_us();
}

}  // namespace

RelayLandCalls real_relay_land_calls() noexcept {
  RelayLandCalls r;
  // ---- Host methods of other steps: defaults until host-21 ----
  r.signal = [](Host&, std::array<u64, 2>&, usize) -> std::expected<u64, WinError> {
    return std::unexpected(error_from_hresult(static_cast<i32>(E_NOTIMPL)));
  };
  r.phase = [](bool) {};
  r.removal_data = [](Host&, std::span<const list::HostList* const>) -> std::string { return {}; };
  r.log_messages = [](Host&) {};
  // ---- the rest ----
  r.device_removed = [](Host& host) {
    return host.device != nullptr && device_calls().removed_reason(host.device) < 0;
  };
  r.hosts = [](const queue::Taken& lists) -> std::vector<const list::HostList*> {
    const FlightCalls& f = flight_calls();
    if (f.hosts_of == nullptr) return {};
    return f.hosts_of(lists);
  };
  r.say_flights = [](std::span<const Flight* const> flights, std::string_view what, usize noted, bool error) {
    say_flights(flights, what, noted, error);
  };
  r.last_notes = [](std::span<const list::HostList* const> runs) { return last_notes(runs); };
  r.relay_card_back = [](Host& host, std::span<const CardPlan* const> plans, std::optional<RelayFetchList>& fetch) {
    relay_card_back(host, plans, fetch);
  };
  r.relay_hand_back = [](std::span<const Declared> back) { relay_hand_back(back); };
  r.read_backs = [](const list::HostList& list) { read_backs(list); };
  r.release = [](const Flight& flight) { release(flight); };
  r.layers_landed = [](std::vector<cardzones::Layer>& layers, usize run, cardzones::Sending sent) {
    cardzones::layers_landed(layers, run, sent);
  };
  r.landed = [](usize queue, const list::HostList& list, cardzones::Sending sent) {
    cardzones::landed(queue, list, sent);
  };
  r.card_done = [](CardPlan plan) { card_done(std::move(plan)); };
  r.write = [](const queue::Written& what, usize at, usize bytes) { what.write(reinterpret_cast<u8*>(at), bytes); };
  r.settle_late_signal = [](fence::FenceRef fence, u64 value) { settle_late_signal(std::move(fence), value); };
  r.presents_landed = [](u64 last) { presents_landed_at(last, report_now()); };
  r.bury = [](u64 last) { bury(last); };
  r.in_air_changed = [](std::span<const shadow::Range> written,
                        std::span<const std::tuple<usize, usize, usize>> by_copy) { in_air_changed(written, by_copy); };
  r.working = [](bool on) { return working(on); };
  // `since` is on RelayBackCalls' clock: the stretch measured there, ending now on the report's.
  r.stood = [](u64 since) {
    const u64 took = relay_back_calls().now_us() - since;
    const u64 now = report_now();
    stood_at(now - std::min(now, took), now);
  };
  r.card_merge = [](shadow::Shadow& copy, usize at, std::span<const u8> gpu, std::vector<u8>& title) -> usize {
    return copy.card_merge(at, gpu, title);
  };
  return r;
}

void fill_relay_hooks() noexcept {
  LandCalls land = land_calls();
  land.relay_land = [](std::vector<Late> items, std::optional<RelayFetchList>& fetch, bool fence_removed) {
    if (Host* h = host()) {
      relay_land(*h, std::move(items), fetch, fence_removed);
    } else if (fence_removed) {
      host::fail("host GPU device removed at the relay fence");
    }
  };
  set_land_calls(land);
  mips::MipsHooks m = mips::mips_hooks();
  m.host_can_premake = [] {
    const Host* const h = host();
    return h != nullptr && h->device != nullptr;
  };
  m.host_read_now = [](ID3D12Resource* texture, std::span<const std::pair<u32, texevents::PlacedFootprint>> parts,
                       u64 total, std::vector<u8>* out) -> bool {
    Host* h = host();
    if (h == nullptr) return false;
    std::vector<std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT>> placed;
    placed.reserve(parts.size());
    for (const auto& [sub, f] : parts) {
      D3D12_PLACED_SUBRESOURCE_FOOTPRINT p{};
      p.Offset = f.offset;
      p.Footprint.Format = static_cast<DXGI_FORMAT>(f.format);
      p.Footprint.Width = f.width;
      p.Footprint.Height = f.height;
      p.Footprint.Depth = f.depth;
      p.Footprint.RowPitch = f.row_pitch;
      placed.emplace_back(sub, p);
    }
    std::optional<std::vector<u8>> got = read_now(*h, texture, placed, total);
    if (!got) return false;
    if (out != nullptr) *out = std::move(*got);
    return true;
  };
  mips::set_mips_hooks(m);
}

}  // namespace larp::gpu::host

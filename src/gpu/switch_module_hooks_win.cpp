// The C++ GPU layer's switch-on, part j item 29 (gpu/switch_hooks.h): the entries the modules leave for the other
// ported modules (reflex, framewaits, rt's slots, overlay, bufobj, cardzones, dlss, hostmem, cardmem, dxgi, capture,
// watch), each pointed at the function the Rust calls there (rs-patched larp-gpu).
// Before any header that brings in the Windows SDK's `small`/`interface` macros (as switch_on_win.cpp does).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/switch_hooks.h"

#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/capture.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/dxgi.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/overlay.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pix_module.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/reflex.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/tablefill.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/watch.h"

#include <d3d12.h>

namespace larp::gpu {
namespace {

// make.rs's progress_panel (1851-1873) from what pipeline_make_win.cpp's progress_panel gives: the title and the
// count on a plain row, the bar under it, fitted to the columns.
overlay::Panel progress_panel(const pipeline::ProgressPanel& p) {
  overlay::Row head;
  head.band = overlay::Band(overlay::Band::Plain);
  head.spans.push_back(overlay::Span{0, std::string(p.title), overlay::Tone(overlay::Tone::Text)});
  head.spans.push_back(overlay::Span{p.count_column, p.count, overlay::Tone(overlay::Tone::Value)});
  overlay::Row bar;
  bar.band = overlay::Band(overlay::Band::Meter);
  bar.band.parts.emplace_back(p.filled, p.colour);
  bar.band.mark = std::nullopt;
  bar.band.thick = static_cast<u8>(p.thick);
  overlay::Panel panel;
  panel.columns = p.columns;
  panel.rows.push_back(std::move(head));
  panel.rows.push_back(std::move(bar));
  return std::move(panel).fit(p.columns);
}

}  // namespace

void fill_switch_module_hooks() {
  // frame.rs's wait: reflex::submit_begin, framewaits::slept.
  frame::FrameHooks fr = frame::frame_hooks();
  fr.reflex_submit_begin = [] { reflex::submit_begin(); };
  fr.slept = [](u64 us) { framewaits::slept(us); };
  frame::set_frame_hooks(fr);

  // queue.rs's present (1277, 1279): reflex::present_begin / present_end.
  queue::QueueHooks qu = queue::queue_hooks();
  qu.reflex_present_begin = [] { return reflex::present_begin(); };
  qu.reflex_present_end = [](u64 frame) { reflex::present_end(frame); };
  queue::set_queue_hooks(qu);

  // pipeline/host.rs 770: rt::is_positions_slot; make.rs: overlay::show_at_top(progress_panel(..)), hide_top.
  pipeline::PipelineHooks pi = pipeline::pipeline_hooks();
  pi.rt_is_positions_slot = [](u8 slot) { return draw::is_positions_slot(slot); };
  pi.overlay_show_at_top = [](const pipeline::ProgressPanel& panel) { overlay::show_at_top(progress_panel(panel)); };
  pi.overlay_hide_top = [] { overlay::hide_top(); };
  pipeline::set_pipeline_hooks(pi);

  // list.rs: bufobj::destination, bufobj::in_one.
  list::ListHooks li = list::list_hooks();
  li.bufobj_destination = [](usize at, usize len) { bufobj::destination(at, len); };
  li.bufobj_in_one = [](usize at, usize len) { return bufobj::in_one(at, len); };
  list::set_list_hooks(li);

  // dlssfg.rs's presenting: cardzones::times and the OwnerLanded's zones.
  dlssfg::DlssfgCalls dc = dlssfg::dlssfg_calls();
  dc.card_times = [] { return cardzones::times(); };
  dc.zones_begin = [](cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* list, const char* name) {
    z.begin(list, name);
  };
  dc.zones_close = [](cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* list) { z.close(list); };
  dc.zones_not_sent = [](cardzones::OwnerLanded& z) { z.not_sent(); };
  dc.zones_landed = [](cardzones::OwnerLanded& z) { z.landed(); };
  dc.zones_mark = [](cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* list, const char* name) {
    z.mark(list, name);
  };
  dlssfg::set_dlssfg_calls(dc);

  // tablefill.rs: cardzones::times.
  tablefill::TablefillCalls tf = tablefill::tablefill_calls();
  tf.times = [] { return cardzones::times(); };
  tablefill::set_tablefill_calls(tf);

  // overlay/perf.rs: hostmem::now()'s card account (408-412), cardmem::figures().map(target) (545).
  present::PresentHooks pr = present::present_hooks();
  pr.hostmem_card = [] {
    present::PresentHooks::CardAccount a;
    const hostmem::Account now = hostmem::now();
    for (const auto& [pool, bytes] : now.largest(hostmem::Place::Card))
      a.largest.push_back({static_cast<usize>(pool), std::string(hostmem::name(pool)), bytes});
    a.free = now.free[static_cast<usize>(hostmem::Place::Card)];
    a.total = now.total(hostmem::Place::Card);
    return a;
  };
  pr.cardmem_target = []() -> std::optional<u64> {
    const std::optional<cardmem::Figures> f = cardmem::figures();
    if (!f) return std::nullopt;
    return cardmem::effective_target(*f);
  };
  present::set_present_hooks(pr);

  // sharpen.rs: dlss::upscaler().
  sharpen::SharpenCalls sh = sharpen::sharpen_calls();
  sh.upscaler = [] { return dlss::upscaler(); };
  sharpen::set_sharpen_calls(sh);

  // host.rs's present: larp_core::NATIVE_OUTPUT (17129), capture::wanted / listed (17217, 17288), read_back
  // (17292, 17294), save_read_back (17338; the read-back buffer then dropped, as the Rust's).
  host::ShowCalls sc = host::show_calls();
  sc.native_output = [] { return dxgi::native_output(); };
  sc.capture_wanted = [](u64 frame) { return capture::wanted(frame); };
  sc.capture_listed = [](u64 frame) { return capture::listed(frame); };
  sc.capture_read_back = [](const host::Host& host, ID3D12GraphicsCommandList* list,
                            ID3D12Resource* texture) -> std::optional<host::ReadBack> {
    const std::optional<capture::ReadBack> r = capture::read_back(host.device, list, texture);
    if (!r) return std::nullopt;
    return host::ReadBack{r->buffer, r->footprint};
  };
  sc.capture_save_read_back = [](u64 frame, const host::ReadBack& read) {
    if (read.buffer == nullptr) return;
    capture::save_read_back(frame, read.buffer, read.footprint);
    read.buffer->Release();
  };
  host::set_show_calls(sc);

  // host.rs's batches: watch::kept, ask_ahead, ask_ahead_done, wrote, ask_once_end.
  host::BatchCalls bc = host::batch_calls();
  bc.watch_kept = [] { return watch::kept(); };
  bc.watch_ask_ahead = [](std::span<const std::pair<usize, usize>> ranges) { watch::ask_ahead(ranges); };
  bc.watch_ask_ahead_done = [] { watch::ask_ahead_done(); };
  bc.watch_wrote = [](usize at, usize len) { watch::wrote(at, len); };
  bc.watch_ask_once_end = [] { watch::ask_once_end(); };
  host::set_batch_calls(bc);

  // list.rs, queue.rs: pix/ (PixHooks, PipelineHooks::pix_capturing).
  pix::own::install();

  // pager.rs's line: texevents::placed_in.
  pager::PagerHooks pg = pager::pager_hooks();
  pg.texevents_placed_in = [](u64 base, u64 len, u64* textures, u64* bytes, u64* pages) {
    const texevents::PlacedIn in = texevents::placed_in(base, len);
    *textures = in.textures;
    *bytes = in.bytes;
    *pages = in.pages;
  };
  pager::set_pager_hooks(pg);
}

}  // namespace larp::gpu

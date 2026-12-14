// The C++ GPU layer's switch-on, part j section 4 (gpu/switch_hooks.h): the entries the modules leave for host-21,
// each pointed at the function the Rust calls there (rs-patched larp-gpu; the call sites are named by each entry).
// Before any header that brings in the Windows SDK's `small`/`interface` macros (as switch_on_win.cpp does).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/switch_hooks.h"

#include <array>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/allocators.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_gone.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/host_texsends.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/staging.h"
#include "larp/gpu/texevents.h"
#include "larp_build_name.h"  // generated: LARP_BUILD_NAME (CMakeLists.txt gives this file the folder)

#include <d3d12.h>

namespace larp::gpu {
namespace {

using hostmem::Pool;

// host.rs's build_name: the build's name trimmed, "dev" when there is none (the exe's LARP_BUILD_NAME: what the
// Rust layer gets as LARP_BUILD, else the checkout's cpp-<commit>).
std::string_view build_name() {
  std::string_view name = LARP_BUILD_NAME;
  while (!name.empty() && (name.front() == ' ' || name.front() == '\t' || name.front() == '\r' || name.front() == '\n'))
    name.remove_prefix(1);
  while (!name.empty() && (name.back() == ' ' || name.back() == '\t' || name.back() == '\r' || name.back() == '\n'))
    name.remove_suffix(1);
  return name.empty() ? std::string_view{"dev"} : name;
}

// A reference handed to host::retire: released when the retirement drops it (the Rust's ID3D12Resource moved in).
struct Held {
  ID3D12Resource* p = nullptr;
  explicit Held(ID3D12Resource* r) noexcept : p(r) {}
  Held(Held&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
  Held& operator=(Held&&) = delete;
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() {
    if (p != nullptr) p->Release();
  }
};

void retire_reference(ID3D12Resource* object) {
  if (object != nullptr) host::retire(Held(object));
}

// host::host()'s device, borrowed (null: no host).
ID3D12Device* host_device() {
  host::Host* h = host::host();
  return h != nullptr ? h->device : nullptr;
}

// host()?.upload_buffer(pool, bytes) as the modules take it: the buffer (the caller's reference) and its mapping.
bool upload_into(Pool pool, u64 bytes, ID3D12Resource** buffer, u8** data) {
  host::Host* h = host::host();
  if (h == nullptr) return false;
  const std::optional<host::UploadBuffer> made = h->upload_buffer(pool, bytes);
  if (!made) return false;
  *buffer = made->buffer;
  *data = made->data;
  return true;
}
bool upload_buffer_upload(u64 bytes, ID3D12Resource** buffer, u8** data) {
  return upload_into(Pool::Upload, bytes, buffer, data);
}

// host::name(object, || what.to_owned()).
void name_object(void* object, std::string_view what) {
  host::name(object, [what] { return std::string(what); });
}

[[noreturn]] void fail_with(std::string_view what) { host::fail(std::string(what)); }

// queue.rs's textures: resource::host_side's and host_copy's HostTexture, held as queue's opaque HostTexture.
queue::HostTexture opaque(std::shared_ptr<resource::HostTexture> texture) { return texture; }
std::shared_ptr<resource::HostTexture> texture_of(const queue::HostTexture& t) {
  return std::const_pointer_cast<resource::HostTexture>(std::static_pointer_cast<const resource::HostTexture>(t));
}

}  // namespace

void fill_switch_hooks() {
  // 24. host.rs's build_name (host::create's log line, the meter's caption).
  host::CreateCalls create = host::create_calls();
  create.build_name = &build_name;
  host::set_create_calls(create);

  // 25. frame.rs's wait: host::tick at every frame (G1's clock, host_clock.h).
  frame::FrameHooks fr = frame::frame_hooks();
  fr.host_tick = [] { host::tick(); };
  frame::set_frame_hooks(fr);

  // host.rs's card_ready for shadow (host_texsends.h): on master, filled by no install.
  host::fill_texsends_hooks();

  // 26. shadow.rs: retire (3638, 3673, 3770, 4618), retire_release (1638), references (1568, 1621, 1685),
  // retired_waiting (1691), trail (1629), private_resident (1695).
  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.retire = [](shadow::ShadowRef copy) { host::retire(std::move(copy)); };
  lookup.retire_release = [](usize bytes, shadow::ShadowRef copy) { host::retire_release(bytes, std::move(copy)); };
  lookup.references = [](const shadow::HostRef& buffer) -> u32 {
    if (buffer == nullptr) return 0;
    return host::gone_calls().references(static_cast<ID3D12Resource*>(buffer.get()));
  };
  lookup.retired_waiting = [] { return u64{host::retired_waiting()}; };
  lookup.trail = [](const std::string& text) { host::trail(text); };
  lookup.private_resident = [] { return host::private_resident(); };
  shadow::set_lookup_hooks(lookup);
  shadow::ShadowHooks table = shadow::shadow_hooks();
  table.retire = [](shadow::ShadowRef copy) { host::retire(std::move(copy)); };
  shadow::set_shadow_hooks(table);

  // heapfeed.rs 2306: host::retire(q.buffer).
  heapfeed::HeapfeedHooks feed = heapfeed::heapfeed_hooks();
  feed.host_retire = &retire_reference;
  // heapfeed.rs send (the path with LARP_OPT_COPY_BATCH off): host.copy_send_refs(number, copies).
  feed.host_copy_send = [](u64 number, ID3D12Resource* to, std::span<const heapfeed::Queued> copies) {
    host::Host* const h = host::host();
    if (h == nullptr) return;
    std::vector<host::CopyRef> refs;
    refs.reserve(copies.size());
    for (const heapfeed::Queued& q : copies)
      refs.push_back(host::CopyRef{host::CopyClass::Heap, to, q.buffer.get(), q.offset, q.at, q.len});
    host::copy_send_refs(*h, number, refs);
  };
  heapfeed::set_heapfeed_hooks(feed);

  // resource.rs: host() (291, 480, 2003, 2344), device10 (2393), uav_buffer(Pool::Textures) (538), note_texture
  // (515, 2390, 2500), retire (2681, 2683).
  resource::ResourceHooks res = resource::resource_hooks();
  res.host_device = &host_device;
  res.host_device10 = []() -> ID3D12Device10* {
    host::Host* h = host::host();
    return h != nullptr ? h->device10() : nullptr;
  };
  res.host_uav_buffer = [](u64 bytes) -> ID3D12Resource* {
    host::Host* h = host::host();
    return h != nullptr ? h->uav_buffer(Pool::Textures, bytes) : nullptr;
  };
  res.host_note_texture = [](const char* what, ID3D12Resource* texture) { host::note_texture(what, texture); };
  res.host_retire = [](std::shared_ptr<void> object) { host::retire(std::move(object)); };
  resource::set_resource_hooks(res);

  // texevents.rs: host() (198, 343, 510, 578, 1029), finished (661), retire (676), frame_thread (966),
  // upload_buffer(Pool::Upload) (1032, 1036), name (1037), started (1744).
  texevents::TexeventsHooks tex = texevents::texevents_hooks();
  tex.host_device = &host_device;
  tex.host_retire = &retire_reference;
  tex.host_finished = [] { return host::finished(); };
  tex.host_started = [] { return host::started(); };
  tex.host_upload_buffer = &upload_buffer_upload;
  tex.host_name = [](ID3D12Resource* object, const char* what) { name_object(object, what); };
  tex.host_frame_thread = [] {
    pager::mark_non_parking_thread();
    host::frame_thread();
  };
  texevents::set_texevents_hooks(tex);

  // descriptor/host.rs: log_video_memory (380, 393), card_mapped_buffer / upload_buffer(Pool::Bind) (496, 499),
  // name (506), retire (1405, 1494, 1517).
  descriptor::host::HostHooks dh = descriptor::host::host_hooks();
  dh.device = &host_device;
  dh.log_video_memory = [](const char* what) {
    if (host::Host* h = host::host()) host::log_video_memory(h->adapter, what);
  };
  dh.card_mapped_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    host::Host* h = host::host();
    if (h == nullptr) return false;
    const std::optional<host::MappedBuffer> made = h->card_mapped_buffer(Pool::Bind, bytes);
    if (!made) return false;
    *buffer = made->buffer;
    *data = made->data;
    return true;
  };
  dh.upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    return upload_into(Pool::Bind, bytes, buffer, data);
  };
  dh.name = [](ID3D12Resource* object, const char* what) { name_object(object, what); };
  dh.retire = &retire_reference;
  descriptor::host::set_host_hooks(dh);

  // descriptor/stage.rs: retire_release(0, resource) (275, 477), reap_now(0, ready) (521).
  descriptor::stage::StageHooks stage = descriptor::stage::stage_hooks();
  stage.host_retire_release = [](descriptor::host::Kept resource) { host::retire_release(0, std::move(resource)); };
  stage.host_reap_now = [](std::shared_ptr<void> object) { host::reap_now(0, std::move(object)); };
  descriptor::stage::set_stage_hooks(stage);

  // staging.rs: finished (115), upload_buffer(Pool::Upload) (232), name (235).
  staging::StagingHooks st = staging::staging_hooks();
  st.host_finished = [] { return host::finished(); };
  st.host_upload_buffer = &upload_buffer_upload;
  st.host_name = [](ID3D12Resource* buffer, std::string_view name) { name_object(buffer, name); };
  staging::set_staging_hooks(st);

  // allocators.rs: fail (113), host() (240). barriers.rs: fail (381).
  allocators::AllocatorsHooks al = allocators::allocators_hooks();
  al.host_device = &host_device;
  al.host_fail = &fail_with;
  allocators::set_allocators_hooks(al);
  barriers::BarriersHooks ba = barriers::barriers_hooks();
  ba.host_fail = &fail_with;
  barriers::set_barriers_hooks(ba);

  // poolheap.rs: host() (291), name (408). ownedslab.rs: host() (177), name (198).
  poolheap::PoolheapHooks ph = poolheap::poolheap_hooks();
  ph.host_device = &host_device;
  ph.host_name = [](ID3D12Object* object, std::string_view what) { name_object(object, what); };
  poolheap::set_poolheap_hooks(ph);
  ownedslab::OwnedslabHooks os = ownedslab::ownedslab_hooks();
  os.host_device = &host_device;
  os.host_name = [](ID3D12Heap* heap, std::string (*name)()) { host::name(heap, name); };
  ownedslab::set_ownedslab_hooks(os);

  // pipeline: host.rs's mesh_shaders (pipeline/host.rs 689), depth_bounds (908); blobs.rs trail (717, 763);
  // make.rs private_resident (2531), is_amd (2595); manifest.rs nvidia_driver_version, is_nvidia_blackwell
  // (435, 436); the pipelines' names.
  pipeline::PipelineHooks pi = pipeline::pipeline_hooks();
  pi.host_device = &host_device;
  pi.host_mesh_shaders = [] {
    host::Host* h = host::host();
    return h != nullptr && h->mesh_shaders();
  };
  pi.host_depth_bounds = [] {
    host::Host* h = host::host();
    return h != nullptr && h->depth_bounds();
  };
  pi.host_name = [](ID3D12PipelineState* pso, std::string_view name) { name_object(pso, name); };
  pi.host_trail = [](std::string what) { host::trail(std::move(what)); };
  pi.host_private_resident = [] { return host::private_resident(); };
  pi.host_is_amd = [] {
    host::Host* h = host::host();
    return h != nullptr && host::is_amd(h->adapter);
  };
  pi.host_nvidia_driver_version = []() -> std::optional<u32> {
    host::Host* h = host::host();
    return h != nullptr ? h->nvidia_driver_version() : std::nullopt;
  };
  pi.host_is_nvidia_blackwell = [] {
    host::Host* h = host::host();
    return h != nullptr && h->is_nvidia_blackwell();
  };
  pipeline::set_pipeline_hooks(pi);

  // list.rs: uav_buffer(Pool::Bind) (1333, 1608), read_back_buffer(Pool::ReadBack) (1703).
  list::ListHooks li = list::list_hooks();
  li.host_uav_buffer = [](u64 bytes) -> ID3D12Resource* {
    host::Host* h = host::host();
    return h != nullptr ? h->uav_buffer(Pool::Bind, bytes) : nullptr;
  };
  li.host_read_back_buffer = [](u64 bytes) -> ID3D12Resource* {
    host::Host* h = host::host();
    return h != nullptr ? h->read_back_buffer(Pool::ReadBack, bytes) : nullptr;
  };
  list::set_list_hooks(li);

  // pager.rs 280: host().map_or(0, |h| h.adapter_memory()).
  pager::PagerHooks pa = pager::pager_hooks();
  pa.host_adapter_memory = []() -> u64 {
    host::Host* h = host::host();
    return h != nullptr ? host::adapter_memory(h->adapter) : 0;
  };
  pa.may_park = &pager::runtime_caller_may_park;
  pager::set_pager_hooks(pa);

  // hudless.rs 220: host::swap_format.
  hudless::HudlessHooks hu = hudless::hudless_hooks();
  hu.host_swap_format = [](u32 format) -> std::optional<u32> {
    const std::optional<i32> swap = host::swap_format(static_cast<i32>(format));
    if (!swap) return std::nullopt;
    return static_cast<u32>(*swap);
  };
  hudless::set_hudless_hooks(hu);

  // overlay.rs upload_buffer(Pool::Upload) (1021, 1043); overlay/perf.rs host().and_then(video_memory_groups)
  // (543); reflex.rs, slfg.rs, dlssfg.rs: host()'s device.
  present::PresentHooks pr = present::present_hooks();
  pr.host_upload_buffer = [](u64 bytes) -> std::optional<present::PresentHooks::Upload> {
    ID3D12Resource* buffer = nullptr;
    u8* data = nullptr;
    if (!upload_buffer_upload(bytes, &buffer, &data)) return std::nullopt;
    return present::PresentHooks::Upload{buffer, data};
  };
  pr.host_video_memory_groups = []() -> std::optional<std::array<std::array<u64, 4>, 2>> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    return host::video_memory_groups(h->adapter);
  };
  pr.host_device = &host_device;
  present::set_present_hooks(pr);

  // queue.rs: host() (the present's), frame_thread (203), and the present (1257-1279): resource::host_side's
  // texture, resource::host_copy of each plane over it, host.present(&texture, &over, frame).
  queue::QueueHooks qu = queue::queue_hooks();
  qu.host = [] { return host::host() != nullptr; };
  qu.host_frame_thread = [] {
    pager::mark_non_parking_thread();
    host::frame_thread();
  };
  qu.resource_host_side = [](queue::This resource) { return opaque(resource::host_side(resource).host); };
  qu.resource_host_copy = [](queue::This resource) { return opaque(resource::host_copy(resource)); };
  qu.host_present = [](const queue::HostTexture& shown, std::span<const queue::HostTexture> over, u64 frame) {
    pager::mark_non_parking_thread();
    host::Host* h = host::host();
    if (h == nullptr || shown == nullptr) return;
    std::vector<std::shared_ptr<resource::HostTexture>> planes;
    planes.reserve(over.size());
    for (const queue::HostTexture& plane : over)
      if (plane != nullptr) planes.push_back(texture_of(plane));
    (void)host::present(*h, *texture_of(shown), planes, frame);
  };
  queue::set_queue_hooks(qu);

  // shadow.rs 899: host::frame_thread on each kept thread.
  shadow::WideHooks wide = shadow::wide_hooks();
  wide.frame_thread = [] {
    pager::mark_non_parking_thread();
    host::frame_thread();
  };
  shadow::set_wide_hooks(wide);

  // host.rs's std::process::exit and crate::frame::current (host_adapter.cpp's fallbacks, said here).
  host::AdapterCalls ad = host::adapter_calls();
  ad.exit = [](i32 code) { std::exit(code); };  // NOLINT(concurrency-mt-unsafe): the run ends
  ad.frame = [] { return frame::current(); };
  host::set_adapter_calls(ad);
}

}  // namespace larp::gpu

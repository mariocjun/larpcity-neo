// The parts of the pipelines under larp-gpu's pipeline/: `created` (the list
// of the title's creations kept on disk), `blobs` (compiled host pipelines
// kept on disk, one cached blob each) and `make` (the workers that make host
// pipelines). The layer's other parts call gpu/pipeline.h; these are here for
// each other and for the tests.
#pragma once

#include <algorithm>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/gpu/pipeline.h"

namespace larp::gpu::pipeline {

namespace detail {
// Rust's u64::from_str_radix(text, 16).
[[nodiscard]] std::optional<u64> hex_u64(std::string_view text) noexcept;
// Lower-case hex of `bytes`.
[[nodiscard]] std::string hex(std::span<const u8> bytes);
// A file's bytes; none if it is not there or does not read (`missing`: which).
[[nodiscard]] std::optional<std::vector<u8>> read_file(const Path& path, bool* missing = nullptr);
// An environment variable, if set.
[[nodiscard]] std::optional<std::string> env(const char* name);
// Starts a thread of ours that runs for the rest of the process; whether it started.
bool spawn(std::string name, std::function<void()> body, bool below_normal = false, usize stack = 0);
// Containers kept (0) and their bytes (1).
[[nodiscard]] u64 kept_containers(usize which) noexcept;
// The hash of the first of `shaders` that LARP_SKIP_PIPELINES names, if any.
[[nodiscard]] std::optional<std::string> skipped(std::span<const std::shared_ptr<Shader>> shaders);
// The shared container for `bytes`, whose full content hash is `full`
// (computed from these bytes, not from a pipeline's short recorded name).
[[nodiscard]] std::shared_ptr<Shader> shader_hashed(std::string_view stage, std::span<const u8> bytes,
                                                    const std::array<u8, 32>& full);

// ---- host.rs ----
// The root signature `device` makes of the serialized `bytes`, made once per
// device and bytes and shared by every host pipeline with them (a reference
// of the caller's in `out`). A failure is not kept.
Hresult cached_root(ID3D12Device* device, std::span<const u8> bytes, ID3D12RootSignature** out);
// Tests: lets go of the root signatures kept by `cached_root` and of the host
// device's ID3D12Device2, so that a test's device can be released whole.
void forget_host();
// How `with_rect_fallback` ended: made (with the rectangle geometry stage if
// `with_gs`); passed over, its blob on disk (not made now, and not refused);
// or refused by the host (`error`).
struct Fallback {
  enum How : u8 { Made, PassedOver, Refused } how = Refused;
  bool with_gs = false;
  Hresult error = 0;
};
// A graphics pipeline by `make(with_gs)`: with the rectangle geometry stage
// if `gs`, once more without it (after `retrying`) if the host refused that.
// A creation `passed_over` says was passed over, the first or the one without
// the geometry stage, is neither tried again nor refused.
[[nodiscard]] Fallback with_rect_fallback(bool gs, const std::function<Hresult(bool with_gs)>& make,
                                          const std::function<bool()>& passed_over,
                                          const std::function<void()>& retrying);
}  // namespace detail

namespace make {
class Pending;
}

// ---- created.rs ----
//
// Every pipeline the title creates, kept on disk as the title described it
// with the containers of its shaders, so that the next start can make the
// host pipeline of each before the title creates it (make's `listed`).
//
// A record is one creation: its shaders by stage and container hash, then
// the subobjects of its stream that the graphics state reads, as the title
// passed them, with an input layout's elements and names written out in
// place of its pointers. A record replayed goes through the same reading as
// the title's call.
//
// Four files beside the pipelines' blobs, in the Rust's layout. kFile: kTag,
// then each record behind its length. kShadersFile: the containers the
// records name. kQuadsFile: the keys of the pipelines a draw asked a quad
// mask variant of, a line each. kDrawnFile: the keys of the graphics
// pipelines a draw asked for, a line each. A run appends what the files lack;
// a file's reading ends at the first record that does not read (one a kill
// cut short), and the next append writes over it.
namespace created {

inline constexpr std::string_view kFile = "created-pipelines.bin";
inline constexpr std::string_view kTag = "VICPSOS1";
inline constexpr std::string_view kShadersFile = "created-shaders.bin";
inline constexpr std::string_view kShadersTag = "VICPSHD1";
inline constexpr std::string_view kQuadsFile = "quad-pipelines.txt";
inline constexpr std::string_view kDrawnFile = "drawn-pipelines.txt";
// What a catalog file is read and written through.
inline constexpr usize kCatalogBufferCapacity = usize{64} << 10;

// The stages a record names, by their number in it.
inline constexpr std::array<std::string_view, 8> kStages = {"vertex",   "pixel",   "domain",        "hull",
                                                            "geometry", "compute", "amplification", "mesh"};
// The input layout's subobject type: the one whose data is pointers.
inline constexpr u32 kInputLayout = 12;

// One creation, taken down while the title's description is read.
class Record {
 public:
  explicit Record(bool stream) {
    if (stream) state_.emplace();
  }
  void shader(const Shader& s);
  // Takes down a subobject the graphics state read: `at` points at a whole
  // subobject of type `kind`, `size` bytes long.
  void subobject(u32 kind, const u8* at, usize size);
  [[nodiscard]] std::vector<u8> body() const;

 private:
  // Per shader: its stage's number, then its container hash.
  std::vector<u8> shaders_;
  u8 count_ = 0;
  // The subobjects of a stream, each as its type, its length and its data;
  // none for a description that is no stream.
  std::optional<std::vector<u8>> state_;
};

// The title created the pipeline with `key`, described by `record`, of
// `shaders`: put aside for the next save, with the containers of its
// shaders, if this run has not seen the key. Nothing is kept without a cache
// folder.
void note(std::string_view key, const Record& record, std::span<const std::shared_ptr<Shader>> shaders);
// A draw asked for the quad mask variant of the pipeline with `key`.
void note_quad(std::string_view key);
// A draw asked for the graphics pipeline with `key`.
void note_drawn(std::string_view key);
// Whether anything waits for a save.
[[nodiscard]] bool waiting();

// Appends what was put aside and the files lack: the containers first, so
// that the list names no shader the store has not. How many creations it
// wrote and how many the list holds then; none with no cache folder or
// nothing put aside; the error's text for a failed write, which leaves what
// it did not write put aside again.
struct Saved {
  usize count = 0;
  usize listed = 0;
  friend bool operator==(const Saved&, const Saved&) = default;
};
[[nodiscard]] std::optional<std::expected<Saved, std::string>> save();

// The keys of the pipelines a draw of some run asked a quad mask variant of.
[[nodiscard]] std::unordered_set<std::string> quads();
// The keys of the graphics pipelines a draw of some run asked for.
[[nodiscard]] std::unordered_set<std::string> drawn();

// The shader store's containers, borrowed from the file's bytes, each made a
// shared Shader (pipeline's `shader_hashed`) when a record first names it.
class ListedShaders {
 public:
  explicit ListedShaders(std::span<const u8> bytes);
  // The file's length up to its last whole record.
  [[nodiscard]] u64 whole() const noexcept { return whole_; }
  // The stored containers' hashes, as logged.
  [[nodiscard]] std::unordered_set<std::string> hashes() const;
  // The shader of the container with the short hash; null if the store lacks it.
  [[nodiscard]] std::shared_ptr<Shader> resolve(std::string_view stage, u64 short_hash);

 private:
  struct Entry {
    std::array<u8, 32> full;
    std::span<const u8> bytes;
    std::shared_ptr<Shader> held;
  };
  std::unordered_map<u64, Entry> entries_;
  u64 whole_ = 0;
};

// Graphics states by the raw subobjects of their records, with their
// described text: the records of one state share its decoding and description.
class GraphicsStates {
 public:
  [[nodiscard]] std::pair<std::shared_ptr<const GraphicsState>, std::string_view> get(std::span<const u8> raw);
  [[nodiscard]] usize size() const noexcept { return states_.size(); }

 private:
  struct Hash {
    using is_transparent = void;
    usize operator()(std::string_view v) const noexcept { return std::hash<std::string_view>()(v); }
  };
  std::unordered_map<std::string, std::pair<std::shared_ptr<const GraphicsState>, std::string>, Hash, std::equal_to<>>
      states_;
};

// One creation read back from the file, borrowing the file's bytes.
struct Listed {
  // Stage and container hash.
  std::vector<std::pair<std::string_view, u64>> shaders;
  // A stream's subobjects as the record holds them (each its type, its
  // length and its data); none if it was no stream.
  std::optional<std::span<const u8>> state;

  // The graphics state the title's call made of these subobjects.
  [[nodiscard]] std::shared_ptr<const GraphicsState> graphics() const;
  [[nodiscard]] std::pair<std::shared_ptr<const GraphicsState>, std::string_view> graphics_cached(
      GraphicsStates& cache) const;
  // The key the title pipeline has across runs.
  [[nodiscard]] std::string key() const;
  [[nodiscard]] std::string key_cached(GraphicsStates& cache) const;
  // The key, with the graphics state's description at hand (empty for none).
  [[nodiscard]] std::string key_with(std::string_view described) const;
};
// Visits every whole record of a list file's bytes; the length up to the last
// whole one (0 for a file of another tag, or none).
u64 visit_listed(std::span<const u8> bytes, const std::function<void(const Listed&)>& visit);

// What `read_listed` read of the files: what the first save would otherwise
// read again (`seed`), and how many records name a shader the store lacks.
struct ListedRead {
  struct Index;
  std::unique_ptr<Index> index;
  usize without_shader = 0;
  ListedRead();
  ListedRead(ListedRead&&) noexcept;
  ListedRead& operator=(ListedRead&&) noexcept;
  ~ListedRead();
};
// Reads the list and the shader store in `dir`, handing `hand` each listed
// pipeline whose shaders the store has (it gives back the one shared by key).
[[nodiscard]] std::expected<ListedRead, std::string> read_listed(
    const Path& dir, const std::function<std::shared_ptr<make::Pending>(std::shared_ptr<make::Pending>)>& hand);
// Gives the saves what the listed thread read of the files, so that the first
// save does not read them again; whether it was taken.
bool seed(ListedRead read);

namespace detail {
// The records of a file's bytes (borrowing them), and the length up to the
// last whole one.
[[nodiscard]] std::pair<std::vector<Listed>, u64> parse(std::span<const u8> bytes);
[[nodiscard]] std::pair<std::unordered_map<std::string, std::vector<u8>>, u64> parse_shaders(
    std::span<const u8> bytes);
// The keys of a drawn file's bytes and the length up to the last whole one: a
// short hex tail without a line's end is a torn key.
[[nodiscard]] std::pair<std::unordered_set<std::string>, usize> drawn_index(std::span<const u8> bytes);
// The first 8 bytes of a container's hash, as a record names it; and its 16 hex digits.
[[nodiscard]] u64 short_hash(const std::array<u8, 32>& full) noexcept;
[[nodiscard]] std::array<char, 16> hex_u64(u64 v) noexcept;
// A catalog of its own (the tests'), with the process's functions on it.
struct Catalog;
[[nodiscard]] std::shared_ptr<Catalog> make_catalog();
void note_in(Catalog& catalog, std::string_view key, const Record& record,
             std::span<const std::shared_ptr<Shader>> shaders);
void note_quad_in(Catalog& catalog, std::string_view key);
// (`again`: put aside even if this run noted it, as a failed save puts it back)
void note_drawn_in(Catalog& catalog, std::string_view key, bool again = false);
using AppendShaders = std::function<std::expected<u64, std::string>(const Path& path, u64 whole,
                                                                   std::span<const std::shared_ptr<Shader>> shaders)>;
// `save` of `catalog` into `dir`; `append_shaders` in place of the store's append, if given.
[[nodiscard]] std::optional<std::expected<Saved, std::string>> save_in(Catalog& catalog, const Path& dir,
                                                                       const AppendShaders* append_shaders = nullptr);
bool seed_into(Catalog& catalog, const Path& dir, ListedRead read);
// Whether the catalog's index of the files is one a seed gave and no save checked yet.
[[nodiscard]] bool seeded(Catalog& catalog);
// Tests: forgets what was put aside and what the saves know of the files.
void reset();
}  // namespace detail

}  // namespace created

// ---- blobs.rs ----
//
// Each host pipeline's own cache, GetCachedBlob, is kept in a file of its
// own, named by a hash of all that its host description holds (`name`), and
// handed back at creation as D3D12_CACHED_PIPELINE_STATE. An entry's name is
// split into its first two hex digits and the rest, under a folder of the
// scope: on native Windows one for the adapter, driver and PIX mode
// (`blobs-windows-v1-<adapter>-<driver>-<plain|pix>`, told by
// `set_windows_identity`; without that identity blobs are kept in this
// process alone, within a cap), under Wine `blobs`, `blobs-pix` or
// `blobs-<host>`. A file is a header of ours (kTag, the blob's length and
// the first 16 bytes of its BLAKE3), then the host's blob, as the Rust
// writes it. Entries are written once, by one writer thread below normal
// priority, to a temporary name and renamed when complete.
namespace blobs {

inline constexpr std::string_view kTag = "VICBLOB1";
inline constexpr usize kHeader = 8 + 8 + 16;
// What `pipeline` answers for a creation it passed over.
inline constexpr Hresult kAbort = static_cast<Hresult>(0x8000'4004u);

// Keeps compiled pipelines and the lists of the title's creations in `dir`
// from now on (the first one set stays).
void use_pipeline_cache(Path dir);
// The folder they are kept in, if any.
[[nodiscard]] std::optional<Path> dir();

// The persistent properties of the device used to create native blobs.
struct WindowsIdentity {
  std::array<u8, 32> adapter{};
  u64 driver = 0;
  bool pix = false;
};
// Called once the native device and its capture mode have been selected (the
// first call stays); none: the identity could not be established.
void set_windows_identity(std::optional<WindowsIdentity> identity);

// The name on disk of the pipeline `pipeline` was last asked for on this
// thread, made, loaded or passed over, taken (so none until it is asked for
// another): what `manifest` keeps against a title pipeline's key.
[[nodiscard]] std::optional<std::string> take_last_name();
void note_shared(std::string_view entry);
[[nodiscard]] u64 shared_count() noexcept;
// The folder this run's blobs are kept in: none with the blobs off
// (LARP_PIPELINE_BLOBS=0), without a cache folder, or with blobs kept in
// process.
[[nodiscard]] std::optional<Path> entries_dir();
// Whether the blob named `name` is queued for the writer or on disk: what
// `unless_on_disk` passes a pipeline over for.
[[nodiscard]] bool on_disk(std::string_view name);

// A pipeline's name on disk: the hash of what its host description holds
// (kind, root signature, the translated shaders' code, the graphics state).
[[nodiscard]] std::string name(std::string_view kind, std::span<const u8> root,
                               std::span<const std::span<const u8>> code, std::string_view state);
[[nodiscard]] std::array<u8, kHeader> header(std::span<const u8> blob);

// Names the pipeline this thread makes next: its shaders.
void label(std::string text);

// `make`'s result and whether it was passed over: with `warming`, a graphics
// or mesh pipeline `pipeline` is asked for on this thread meanwhile is not
// created if its entry is on disk or queued for the writer; `make` then sees
// the creation fail, and says nothing of it (`passed_over`).
template <class F>
auto unless_on_disk(bool warming, F&& make);
// Whether `pipeline` passed over the creation it was last asked for on this
// thread, either for warmup or a cached-only miss. Do not try a fallback.
[[nodiscard]] bool passed_over();

// Creates with the cached blob (`cached` null: without one), into `out`.
using Create = std::function<Hresult(const std::vector<u8>* cached, ID3D12PipelineState** out)>;
// The pipeline named `name`, of `kind`: by `create` with its cached blob if
// there is one, else (or if the host refuses it) without, its blob then
// queued for the writer. Returned at once in every case.
Hresult pipeline(std::string_view name, std::string_view kind, const Create& create, ID3D12PipelineState** out);

// Host pipelines made, and created from their blobs, since the start; and
// those not created because their entry was there and nothing asked for
// them: counted by `make` once released (`count_passed_over`), so one a draw
// asked for meanwhile, and that is made after all, is not counted.
[[nodiscard]] u64 made() noexcept;
[[nodiscard]] u64 loaded() noexcept;
[[nodiscard]] u64 passed_over_count() noexcept;
void count_passed_over() noexcept;

// In-play creations of one kind (with a blob or compiled without one), with
// the time in the driver's creation call.
struct InPlay {
  u64 n = 0;
  f64 total_ms = 0;
  f64 longest_ms = 0;
  friend bool operator==(const InPlay&, const InPlay&) = default;
};
// In-play creations from their blob and compiled without one (`in_play`).
[[nodiscard]] std::pair<InPlay, InPlay> in_play_counts() noexcept;
// Successful driver calls on this title thread within one make. A live
// shared pipeline or a failed attempt records no successful driver time.
struct WaitCreations {
  u64 loaded = 0, compiled = 0;
  u64 loaded_us = 0, compiled_us = 0;
  // Accepted blobs only. A file read may hit the OS cache. The remaining
  // loads came from this process's pending or retained bytes.
  u64 file_loads = 0, lookup_us = 0, callback_us = 0, other_scopes = 0;
};
// Count all in-play creations and optionally retain the innermost scope's
// contribution separately. Never infer the latter from global deltas.
template <class F>
auto in_play(F&& f, WaitCreations* sample = nullptr);
// The entries given to the writer and not written yet; and the most at once
// since the start.
[[nodiscard]] u64 queued_writes() noexcept;
[[nodiscard]] u64 queue_peak() noexcept;

// Appends the title's creations the list on disk lacks, and says so.
void save_created();
// The host sweep and long pipeline waits share a 20 s interval. When the
// title created pipelines the list lacks or entries were written since the
// last time, the writer appends to the list and says the counts.
void save_soon();
// At the end: waits up to 2 s for the writer's queue to be written, then
// says the counts.
void end();
// For the report when the host device is removed: the pipeline creations
// running at that moment.
[[nodiscard]] std::string removal_note();
// Before the host device is made: under Wine (vkd3d-proton), with pipelines
// kept on disk, asks vkd3d-proton to keep no cache of its own
// (`pipeline_library_app_cache` in VKD3D_CONFIG).
void prepare_host();

namespace detail {

// Submissions and slow pipeline waits may race. Give just one caller a
// save opportunity per interval. A clean check must not consume it.
class SaveInterval {
 public:
  template <class Dirty, class Queue>
  void request(u64 now, u64 written, Dirty&& dirty, Queue&& queue) {
    constexpr auto relaxed = std::memory_order_relaxed;
    u64 prior = last_.load(relaxed);
    if (now < prior || now - prior < 20'000) return;
    if (written == written_.load(relaxed) && !dirty()) return;
    if (!last_.compare_exchange_strong(prior, now, relaxed)) return;
    if (queue()) written_.store(written, relaxed);
  }

 private:
  std::atomic<u64> last_{0}, written_{0};
};
// During an ahead probe, allow live sharing and verified cached creates
// only. A miss sets passed_over() so mesh and rectangle fallbacks stop.
class CachedOnly {
 public:
  CachedOnly() noexcept;
  ~CachedOnly();
  CachedOnly(const CachedOnly&) = delete;
  CachedOnly& operator=(const CachedOnly&) = delete;

 private:
  std::pair<bool, bool> warming_;
  bool previous_;
};

void set_warming(bool warming, bool passed);
[[nodiscard]] std::pair<bool, bool> warming();
// Exchange this thread's active scope. Outside an in-play make it is null.
WaitCreations* set_in_play(WaitCreations* now) noexcept;
// The entries' folder (entries_dir).
[[nodiscard]] std::optional<Path> entries();

// What a store's entries are scoped by: the native device's identity (none:
// blobs kept in process), or under Wine the capture mode and vkd3d-proton's host.
struct Scope {
  bool native = true;
  std::optional<WindowsIdentity> identity;
  bool pix = false;
  std::optional<std::string> vkd3d;
};
class Store;
// A store under `root` for `scope`, retaining at most `retained_cap` bytes
// of blobs in process when it has no folder.
[[nodiscard]] std::shared_ptr<Store> make_store(const Path& root, const Scope& scope, u64 retained_cap);
[[nodiscard]] std::optional<Path> store_entries(const Store& store);
[[nodiscard]] bool store_on_disk(const Store& store, std::string_view name);
[[nodiscard]] u64 store_retained_bytes(const Store& store);
// `pipeline` in `store` (null: none), for any kind of object: `create` with
// the cached blob or without, `cached_blob` the blob of what it made.
using CreateAny = std::function<Hresult(const std::vector<u8>* cached, void** out)>;
using BlobOf = std::function<Hresult(void* pso, std::shared_ptr<const std::vector<u8>>* blob)>;
Hresult pipeline_in(const Store* store, std::string_view name, std::string_view kind, const CreateAny& create,
                    const BlobOf& cached_blob, void** out);

// The blobs retained in process with no folder for them (`retain`): their
// names oldest first with their sizes, and the sum of those.
struct Retained {
  std::deque<std::pair<std::string, usize>> order;
  u64 bytes = 0;
};
// What `retain` holds at most when LARP_PIPELINE_BLOBS_MEMORY_MB is not set.
inline constexpr u64 kRetainedMbDefault = 1024;
// What the blobs retained in process may take, in bytes
// (LARP_PIPELINE_BLOBS_MEMORY_MB, kRetainedMbDefault if unset or not a
// number; 0 retains none).
[[nodiscard]] u64 retained_cap(std::optional<std::string_view> value) noexcept;
// Retains `blob` under `name` in `map` for this process, the oldest evicted
// first to keep at most `cap` bytes of blobs; one already under `name` leaves
// first, so each name is counted once. A blob larger than `cap` is not
// retained (and with `cap` 0 none is).
void retain(std::unordered_map<std::string, std::shared_ptr<const std::vector<u8>>>& map, Retained& retained,
            std::string_view name, std::shared_ptr<const std::vector<u8>> blob, u64 cap);
// LARP_PIPELINE_BLOBS: `0` or `off` turns the blobs off; unset or any other
// value keeps them.
[[nodiscard]] bool blobs_switch(std::optional<std::string_view> value) noexcept;
// VKD3D_CONFIG with the option added, or none if it is there already.
[[nodiscard]] std::optional<std::string> with_app_cache(std::string_view config);
// The counts the tests read: entries written, in the writer's queue now,
// pipelines whose entry was absent, damaged, and blobs the host refused.
struct Counts {
  u64 written = 0, queue = 0, absent = 0, damaged = 0, refused = 0;
};
[[nodiscard]] Counts counts();
// Tests: forgets the folder, the store, the device's identity and the
// switches read (not the counts).
void reset();
}  // namespace detail

template <class F>
auto in_play(F&& f, WaitCreations* sample) {
  // Puts the thread's earlier state back, however `f` ends.
  WaitCreations local;
  struct Restore {
    WaitCreations* was;
    ~Restore() { detail::set_in_play(was); }
  } restore{detail::set_in_play(sample != nullptr ? sample : &local)};
  return f();
}

template <class F>
auto unless_on_disk(bool warming, F&& make) {
  detail::set_warming(warming, false);
  auto made = make();
  const bool passed = detail::warming().second;
  detail::set_warming(false, false);
  return std::pair(std::move(made), passed);
}

}  // namespace blobs

// ---- samplers.rs ----
//
// Static samplers given to NVIDIA's Windows driver in one order in every run:
// the driver gives each distinct static sampler a place in a table of the
// device's, first come first served, and a compiled pipeline (and its cached
// blob) holds its samplers' places. The title's samplers (kTitle) are made
// right after the device, in the table's order, and kept (`prime`); the
// places are part of a blob's name (`places`).
namespace samplers {

// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
// border, least and greatest LOD (bits).
using Words = std::array<u32, 10>;

// Every static sampler of the title's shaders and of `shaders/replace`.
// Append only: an entry's index is its place, which blobs are named by.
inline constexpr std::array<Words, 25> kTitle = {{
    {0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000},
    {0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000},
    {0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000},
    {0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000},
    {0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000},
    {0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000},
    {0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000},
    {0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000},
    {0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
    {0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000},
}};

// Makes the title's samplers in their order, on NVIDIA under native Windows.
// For the host to call right after the device is made, before anything else
// has a static sampler.
void prime(ID3D12Device* device);
// What the name of a blob takes besides its root signature: the places of its
// samplers. Empty without samplers and where the order does not matter. For a
// sampler outside the fully primed table, the place and name belong to this
// run alone. Call before the root signature is made.
[[nodiscard]] std::vector<u8> places(ID3D12Device* device, std::span<const shader::emit::StaticSampler> samplers);
// Whether a name `places` made on this thread since the last call holds this
// run's own number: its blob is never read in a later run, which must not
// pass the pipeline over for it (`manifest`).
bool take_run_own() noexcept;
// What `places` puts in this run's names, for the identity of the pipelines'
// warm manifest: nothing where the order does not matter ("unordered"), the
// places of kTitle when `prime` made it whole, or this run's own places when
// it refused one.
[[nodiscard]] std::string_view identity();

namespace detail {
[[nodiscard]] Words words(const shader::emit::StaticSampler& s) noexcept;
// (Neo's upstream/0102) Part of the name of every blob with static samplers (`places`). Bumped when a release
// must pass over the blobs with static samplers written before it on native Windows NVIDIA (larp 1.2.2 to
// 1.2.6-rc.1 named them by the places alone), without touching the serialized root signatures or the driver's
// own shader cache. The old blobs stay on disk under names no longer asked for.
inline constexpr u32 kGeneration = 1;
// This run's number (16 bytes, little-endian: the low and the high half).
using RunNumber = std::array<u64, 2>;
// A sampler's place, with this run's number for an unverified place.
struct Place {
  u32 place = 0;
  std::optional<RunNumber> run;
};
// The bytes `places` gives: "sampler places", kGeneration, then each place, followed by this run's number for
// an unverified place. Nothing for no places.
[[nodiscard]] std::vector<u8> encode(std::span<const Place> places);
// `places` without the device: looks each sampler up in `made` (the samplers made, by place), appends one not
// there and calls `unlisted` with it to make it, and gives the bytes of encode. `run` is asked only for a sampler
// whose place is not verified by the pinned table. Production passes an empty table after a failed prime.
[[nodiscard]] std::vector<u8> places_in(std::vector<Words>& made, std::span<const Words> samplers,
                                        const std::function<RunNumber()>& run,
                                        const std::function<void(const Words&)>& unlisted,
                                        std::span<const Words> pinned = kTitle);
// `prime` whatever the adapter (the tests' devices).
void prime_ordered(ID3D12Device* device);
}  // namespace detail

}  // namespace samplers

// ---- manifest.rs ----
//
// The warm manifest: for each title pipeline made in an earlier run of the
// same build, the name of its blob on disk (blobs::name), so that a start
// after the first passes over a pipeline made only for its blob
// (Pending::make) without translating its shaders or describing its host
// pipeline to learn that name.
//
// The file, kFile beside the blobs: kMagic, the identity (32 bytes), then
// records of 32 bytes: the title pipeline's key and its blob's name, 16 bytes
// each (both are 32 hex digits). A torn last record is ignored; of two
// records of one key the later wins. It is written whole, to a temporary name
// renamed over it, by whoever saves the list of creations
// (blobs::save_created), when something changed.
//
// LARP_WARM_MANIFEST: unset, empty, `1`, `on`, `true` or `yes` on; `0`,
// `off`, `false` or `no` off; `verify` makes each pipeline the manifest would
// pass over anyway and warns of an entry whose name differs. Any other value
// warns and is on. Off with the blobs off or kept in process.
namespace manifest {

inline constexpr std::string_view kFile = "warm-manifest-v1.bin";
inline constexpr std::string_view kMagic = "VICMAN01";
// The first of the identity's parts: a change of the format or of what a
// name follows from changes it.
inline constexpr std::string_view kVersion = "warm-manifest-v1";
inline constexpr usize kIdentity = 32;
inline constexpr usize kHeader = 8 + kIdentity;
inline constexpr usize kRecord = 32;

enum class Mode : u8 { Off, On, Verify };
// What Pending::make does with a pipeline: describes and makes it as without
// a manifest; passes it over (its blob is on disk under the name the manifest
// has); or describes it as without a manifest and checks the name against it.
enum class Warm : u8 { Normal, Skip, Verify };
// What Pending::make does with a pipeline made only for its blob (`warming`),
// given whether the manifest has a name for it (`listed`) and whether a blob
// of that name is on disk.
[[nodiscard]] Warm warm_decision(Mode mode, bool warming, bool listed, bool on_disk) noexcept;

// Reads the manifest of this build, if it is on (make's `listed`, before the
// listed pipelines are queued; until then every pipeline is made as without
// one). Hashes the executable, on the calling thread.
void load();
// The mode of a loaded manifest; Off without one.
[[nodiscard]] Mode mode() noexcept;
// The blob's name the manifest has for the title pipeline with `key`.
[[nodiscard]] std::optional<std::string> expected(std::string_view key);
// The title pipeline with `key` was made, loaded or passed over under the
// blob's name `name`. A key or name that is not 32 lower-case hex digits is
// not kept. A name that holds this run's own static sampler places
// (`run_own`) is not kept either, and drops the key's entry.
void note(std::string_view key, const std::optional<std::string>& name, bool run_own);
// Drops the entry of the title pipeline with `key`.
void forget(std::string_view key);
// `verify`: whether the name the pipeline with `key` was described under
// (`actual`) is the one the manifest has; a mismatch is counted and said.
bool verified(std::string_view key, std::string_view expected, const std::optional<std::string>& actual);
// Writes the manifest if it changed: the number of entries written, none
// without a manifest or a change. A failed write is tried again at the next save.
[[nodiscard]] std::optional<std::expected<usize, std::string>> flush();
// Pipelines passed over by the manifest, and entries `verify` found wrong.
[[nodiscard]] u64 skipped() noexcept;
[[nodiscard]] u64 mismatched() noexcept;
void count_skipped() noexcept;

using Entries = std::map<std::array<u8, 16>, std::array<u8, 16>>;

namespace detail {
// Tests only, after the worker fixture has drained and saved its cache.
void detach_loaded() noexcept;
[[nodiscard]] Mode parse_mode(std::optional<std::string_view> value);
// 32 lower-case hex digits as 16 bytes; none for anything else.
[[nodiscard]] std::optional<std::array<u8, 16>> hex16(std::string_view text) noexcept;
// `note` in `entries`; whether that changed them.
bool described_into(Entries& entries, std::string_view key, std::optional<std::string_view> name, bool run_own);
// The file's entries, if it is a manifest of `identity`; and the file of `entries`.
[[nodiscard]] std::optional<Entries> decode(std::span<const u8> bytes, const std::array<u8, kIdentity>& identity);
[[nodiscard]] std::vector<u8> encode(const std::array<u8, kIdentity>& identity, const Entries& entries);
[[nodiscard]] std::expected<void, std::string> write_whole(const Path& path, std::span<const u8> bytes);
// What a blob's name follows from, beyond the title pipeline's key.
struct Parts {
  // The blobs' folder (adapter, driver and PIX mode, or vkd3d-proton's host).
  std::vector<u8> dir;
  // The executable's hash: the translator, the host's description of a
  // pipeline and every other compiled part.
  std::array<u8, 32> exe{};
  // The translation's settings; its sources are in `exe`.
  std::array<u8, 32> translation{};
  bool diagnostics = false;
  // The shader replacements (shader_replace::identity).
  std::array<u8, 32> replacements{};
  // The NVIDIA driver's version and whether the GPU is a Blackwell (they
  // choose a replacement's variant).
  std::optional<u32> driver;
  bool blackwell = false;
  // What the static samplers' places in a name are this run (samplers::identity).
  std::string_view samplers;
  // The loaded D3D12 runtime's modules: path, size and time.
  std::array<std::vector<u8>, 2> modules;
  // The LARP_ and VKD3D_ variables that may change a description.
  std::vector<std::pair<std::string, std::string>> env;

  [[nodiscard]] std::array<u8, kIdentity> identity() const;
};
// Whether the variable `key` may change what a pipeline is described as.
[[nodiscard]] bool affects_blobs(std::string_view key);
// Those of `vars` that `affects_blobs`, sorted by name and value.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> blob_env(
    std::span<const std::pair<std::string, std::string>> vars);
}  // namespace detail

}  // namespace manifest

// ---- make.rs ----
//
// Host pipelines are made by workers, from the start on: every pipeline the
// list of an earlier run names and every one the title creates is queued at
// once, and the title is kept at its menu until the queue is empty
// (`holding_input`), with the count across the top of the picture. A draw or
// dispatch whose pipeline is still not made asks for it ahead of the queue
// and waits (`ready`).
//
// By default a graphics pipeline made before any draw asked for it is
// released as soon as it is made: what its making leaves is its cached blob
// on disk, and the first draw with it makes it again from that blob, on the
// thread that asks. Kept from their making on are: a compute pipeline; a
// graphics pipeline a draw of an earlier run asked for (created's drawn
// file; LARP_KEEP_DRAWN_PIPELINES=0 turns that off) and a quad mask variant,
// both while the Windows commit headroom holds; every graphics pipeline with
// `configure_graphics_pipeline_residency(true)`; and with
// LARP_KEEP_WORLD_LOAD=1 those the title creates during its world's load.
namespace make {

// Where a pipeline stands with the makers.
inline constexpr u8 kNotQueued = 0;
// Listed, or created by the title, and asked for by nothing yet.
inline constexpr u8 kQueued = 1;
// A draw or dispatch asks for it now: ahead of the queued.
inline constexpr u8 kRequested = 2;
inline constexpr u8 kMaking = 3;

inline constexpr u64 kNotAsked = ~u64{0};

// A later hint can strengthen, but never undo, a residency request.
enum class WarmHint : u8 { None, Family, Neighbor, World };

// What a host pipeline is made from, and the host pipeline once made.
class Pending {
 public:
  Pending(Shaders shaders, std::shared_ptr<const GraphicsState> graphics);
  // With the graphics state's description at hand (empty for none).
  Pending(Shaders shaders, std::shared_ptr<const GraphicsState> graphics, std::string_view described);
  [[nodiscard]] static std::shared_ptr<Pending> described(Shaders shaders,
                                                          std::shared_ptr<const GraphicsState> graphics,
                                                          std::string_view described) {
    return std::make_shared<Pending>(std::move(shaders), std::move(graphics), described);
  }
  // What the quad mask variant of `base`'s host pipeline is made from: the
  // same shaders and graphics state, and a key of its own.
  [[nodiscard]] static std::shared_ptr<Pending> quad_of(const std::shared_ptr<Pending>& base);
  ~Pending();
  Pending(const Pending&) = delete;
  Pending& operator=(const Pending&) = delete;

  // What identifies it across runs (shader containers and state).
  [[nodiscard]] const std::string& key() const noexcept { return key_; }
  // Whether it is a compute pipeline.
  [[nodiscard]] bool computes() const noexcept;
  // Whether what a draw or dispatch with it would have written can be lost
  // for good when it is dropped: a dispatch's results are read by later
  // passes and frames, and the title's decoration bake draws its characters'
  // skin once, while it loads.
  [[nodiscard]] bool lasting() const noexcept;
  // Makes the host pipeline, and keeps it if it is kept resident (above), if
  // a draw has asked for it or if it cannot be made (which is kept as the
  // answer); a graphics pipeline nothing has asked for is released, its blob
  // on disk, and stands as not queued again.
  void make();
  // When no workers could start, claim an idle entry under the same lock
  // used to hand it back after warmup. The caller makes it outside the lock.
  [[nodiscard]] bool claim_inline();
  // Leaves a disk-warmed pipeline available to be queued by its first draw
  // (under the queue's lock); whether it did: not one kept resident, nor one
  // asked for.
  bool release_if_unasked(bool keep_resident, bool defer = false);
  // An ahead probe found no usable object. Leave it for a later draw,
  // unless a draw or residency request needs this maker to finish now.
  [[nodiscard]] bool release_ahead_miss();
  // Mark a prediction or world-load request under the worker's release
  // lock. Returns true when this reopens a deferred pipeline.
  bool select_warmup(WarmHint hint);
  [[nodiscard]] bool wants_residency() const noexcept {
    return warm_hint.load(std::memory_order_relaxed) >= WarmHint::Neighbor;
  }
  [[nodiscard]] bool needs_blob_only(bool keep_resident) const noexcept {
    return !keep_resident && asked.load(std::memory_order_relaxed) == kNotAsked;
  }

  Shaders shaders;
  std::shared_ptr<const GraphicsState> graphics;
  std::atomic<u8> queue_state{kNotQueued};
  // The worker making it now, as its index plus one; 0 while no worker is
  // (Queue::pop sets it, the worker clears it when done): whose priority a
  // thread that waits for it raises.
  std::atomic<u32> maker{0};
  // Set once made: the host pipeline, or null for one that cannot be made.
  detail::OnceCell<std::unique_ptr<HostPipeline>> made;
  // The frame a draw or dispatch first asked for it in.
  std::atomic<u64> asked{kNotAsked};
  // It was made with nothing asking for it and released: the title's
  // creation of it queues it no more, the first draw or dispatch with it does.
  std::atomic<bool> warmed{false};
  // A deferral also suppresses ordinary requeueing. No usable blob was
  // established, so it is ineligible for the pipelines-ahead worker.
  std::atomic<bool> deferred{false};
  // Families warm only the driver blob. A selected neighbor or a title
  // creation during world load requests a live object if commit allows.
  std::atomic<WarmHint> warm_hint{WarmHint::None};
  // A budgeted wait already dropped a draw or dispatch with this pipeline:
  // never budget-dropped again (`ready` waits in full).
  std::atomic<bool> dropped_once{false};
  // The quad mask variant of this one's pipeline, made with its graphics state.
  std::shared_ptr<Pending> base;

 private:
  Pending() = default;
  std::string key_;
};

// What identifies a title pipeline across runs: its shaders, by stage and
// container hash, and all its graphics state holds (`described`: its
// GraphicsState::describe, empty for none).
[[nodiscard]] std::string key_of_described(std::span<const std::pair<std::string_view, std::string_view>> shaders,
                                           std::string_view described);
[[nodiscard]] std::string key_of(std::span<const std::pair<std::string_view, std::string_view>> shaders,
                                 const GraphicsState* graphics);
// The key of the quad mask variant of the pipeline with `key`.
[[nodiscard]] std::string quad_key(std::string_view key);

// The one pipeline with `p`'s key (title pipelines by key: the title's
// creation of one the list named gets the one queued or made already, and so
// does a second creation of the same).
[[nodiscard]] std::shared_ptr<Pending> shared(std::shared_ptr<Pending> p);
// At the title's creation of a pipeline: the one with its key, queued for
// the workers. The first creation starts the listed ones.
[[nodiscard]] std::shared_ptr<Pending> created(std::shared_ptr<Pending> p);
// The host pipeline if it is made (or is made within the frame's budget);
// queues it on first use.
[[nodiscard]] const HostPipeline* ready(const std::shared_ptr<Pending>& p);

// Pipelines queued and not made yet; and being made now, by workers and by
// title threads.
[[nodiscard]] u64 waiting() noexcept;
[[nodiscard]] u64 making_now() noexcept;

void feed_watchdog_at(usize at);
[[nodiscard]] bool holding_input() noexcept;
void wait_until_all_made();
void render_phases_hooked();
void configure_graphics_pipeline_residency(bool keep);

// upstream-open/0208 (async pipelines): the frame meter's word each second (host.rs Meter): a second of play
// (500 draws a frame or more) adds its frames, and three seconds in a row that are not (a menu, a loading screen)
// set the count back to 0, so a world loaded again gets its first frames' waits again.
void note_gameplay_frames(u64 frames) noexcept;
void note_non_gameplay_window() noexcept;
// The render phases are ready and the meter has observed at least 120 gameplay frames.
// This gates the optional worker policy. It never changes the explicit wait policy.
[[nodiscard]] bool world_loaded() noexcept;

// The pixel shaders of the title's decoration bake (draw.rs), by the first
// 16 hex digits of their hash.
inline constexpr std::array<std::string_view, 4> kBakePixelShaders = {"c0a7fe77b1862e10", "0d1575a396dfe513",
                                                                      "b7cfd8dda91ebb6b", "280967ad158cee0b"};
// The breakable-glass alpha prepass pixel shader that crashes AMD's shader
// compiler on RDNA 3/4: left out on AMD GPUs unless LARP_AMD_GLASS_PREPASS=1.
inline constexpr std::string_view kAmdGlassPrepass = "cad3ecfdcdcf2a7d";

// Waiting allowed per title frame, over all threads.
inline constexpr u32 kWaitBudgetMs = 500;
// What all of a frame's waits past its budget may take, and what such waits
// may bank (a quarter of the time that passes, up to this).
inline constexpr u32 kLastingFrameMs = 4000;
inline constexpr u32 kLastingBankMs = 8000;
// The title gets its input once the queue has been empty this long.
inline constexpr u32 kHoldEmptyMs = 3000;
// A wait for a pipeline long enough to be seen as a hitch.
inline constexpr u32 kLongWaitMs = 250;
// Additional previously-drawn graphics pipelines are no longer kept once the
// Windows commit headroom drops below this.
inline constexpr u64 kDrawnLowCommitHeadroomBytes = u64{4} << 30;
// The most creations the world's load marks to keep.
inline constexpr u64 kWorldLoadMax = 256;
// The longest the world-load window stays open after the hold.
inline constexpr u64 kWorldLoadWindowMs = 600'000;
// Workers a waiting thread can raise.
inline constexpr usize kBoostable = 64;
// What a preload run waits at most for the blob writer, in seconds.
inline constexpr u64 kPreloadFlushS = 120;

// The progress panel: the count, and a bar under it; "Loading cached
// pipelines" while most of the batch is created from its blobs.
[[nodiscard]] ProgressPanel progress_panel(u64 made, u64 of, bool loading_cache);

namespace detail {
// The listing thread can be reading a large catalog while the queue is
// empty. A whole burst can also start and finish between progress samples.
struct HoldIdle {
  using Clock = std::chrono::steady_clock;
  std::optional<Clock::time_point> since;
  u64 finished_at_empty = 0;

  [[nodiscard]] bool ready(bool listed, u64 queued, u64 finished, Clock::time_point now,
                           std::chrono::milliseconds delay) noexcept {
    if (!listed || queued != 0) {
      since.reset();
      return false;
    }
    if (!since || finished_at_empty != finished) {
      since = now;
      finished_at_empty = finished;
    }
    return now - *since >= delay;
  }
};

// The queue's lines: the asked-for ones go first, then the compute pipelines
// (the slowest to make start with every worker free), then the rest; an entry
// claimed or taken since it was pushed is passed over.
struct Queue {
  std::deque<std::shared_ptr<Pending>> compute_queued, queued, requested;
  // Queues a pipeline, or puts a queued one among those asked for. Whether
  // it is new to the queue, or none if nothing changed.
  [[nodiscard]] std::optional<bool> push(const std::shared_ptr<Pending>& p, u8 priority);
  void push_front_requested(const std::shared_ptr<Pending>& p);
  // The next pipeline for worker `worker` to make, marked as being made by it.
  [[nodiscard]] std::shared_ptr<Pending> pop(usize worker);
};

// How `ready` waits for a pipeline not made yet.
struct BudgetedWait {
  enum Kind : u8 { SkipQuadVariant, Wait, DefaultPath } kind = DefaultPath;
  std::chrono::milliseconds budget{};
  friend bool operator==(const BudgetedWait&, const BudgetedWait&) = default;
};
// A quad mask variant that is not lasting is never waited for unless
// LARP_QUAD_VARIANT_WAIT=1, with or without a wait budget: its draw has the
// base pipeline meanwhile. A lasting one keeps the default wait.
[[nodiscard]] BudgetedWait budgeted_wait(bool lasting, bool is_quad_variant, bool dropped_once,
                                         std::optional<std::chrono::milliseconds> budget, bool quad_variant_waits);
// LARP_PIPELINE_WAIT_MS: milliseconds, none for unset, unreadable or 0.
[[nodiscard]] std::optional<std::chrono::milliseconds> parse_wait_budget(std::optional<std::string_view> raw);
// LARP_KEEP_DRAWN_PIPELINES: off for 0, off, false, no.
[[nodiscard]] bool parse_keep_drawn_pipelines(std::optional<std::string_view> value);
[[nodiscard]] constexpr bool drawn_commit_headroom_low(u64 headroom_bytes) noexcept {
  return headroom_bytes < kDrawnLowCommitHeadroomBytes;
}
// Whether a pipeline `wanted` resident is kept: not while the Windows commit
// headroom is below the drawn-pipeline floor.
[[nodiscard]] constexpr bool kept_under_commit_guard(bool wanted, bool commit_low) noexcept {
  return wanted && !commit_low;
}
[[nodiscard]] constexpr bool keeps_quad_variant(bool is_quad_variant, bool commit_low) noexcept {
  return kept_under_commit_guard(is_quad_variant, commit_low);
}
// A missing draw history must still populate the full cache.
[[nodiscard]] constexpr bool can_defer_warmup(bool compute, bool quad, bool keep, usize history, bool drawn) noexcept {
  return !compute && !quad && !keep && history != 0 && !drawn;
}
// The host pipeline Pending::make ends with (`M`: null or empty for one that
// cannot be made), or none if it was passed over for its blob and released.
// `skip`: the warm manifest passes it over without describing it; otherwise
// `describe` makes it, loads it or passes it over, returning what it made and
// whether it passed it over. Passed over either way, it is released only if
// nothing asked for it meanwhile (`release`); else it is made (`host`).
template <class Describe, class Release, class Host>
auto warm_or_make(bool skip, Describe&& describe, Release&& release, Host&& host)
    -> std::optional<decltype(host())> {
  using M = decltype(host());
  std::pair<M, bool> described = skip ? std::pair<M, bool>(M(), true) : describe();
  if (!described.second) return std::optional<M>(std::move(described.first));
  if (release()) return std::nullopt;
  return std::optional<M>(host());
}
// Which counters a pipeline warm_or_make passed over adds to: the blobs'
// passed-over count, and the manifest's skipped count when the manifest
// passed it over. Neither unless it was released.
[[nodiscard]] constexpr std::pair<bool, bool> passed_over_counted(bool skip, bool released) noexcept {
  return {released, released && skip};
}
// Whether a wait of `waited` is said in the log: a long one once the title
// has its input.
[[nodiscard]] constexpr bool long_in_play(std::chrono::nanoseconds waited, bool holding) noexcept {
  return !holding && waited >= std::chrono::milliseconds(kLongWaitMs);
}
// A released or deferred entry waits for the first draw unless now
// requested for residency. A family selection clears only the deferral.
[[nodiscard]] constexpr bool queue_skips_warmed(bool warmed, bool world, bool deferred = false) noexcept {
  return (warmed || deferred) && !world;
}
[[nodiscard]] constexpr bool world_load_may_mark(u64 marked, bool commit_low) noexcept {
  return kept_under_commit_guard(marked < kWorldLoadMax, commit_low);
}
// Reserve a world-load slot and request residency under the queue's
// release lock. The caller has checked the graphics creation window.
[[nodiscard]] bool mark_world_load(Pending& p, std::atomic<u64>& marked, const std::atomic<bool>& commit_low,
                                   void (*refresh)());
// LARP_KEEP_WORLD_LOAD and LARP_QUAD_PREWARM: on only for `1`.
[[nodiscard]] bool parse_keep_world_load(std::optional<std::string_view> value);
[[nodiscard]] bool parse_quad_prewarm(std::optional<std::string_view> value);
// Whether a creation now falls in the world's load: the render-phase detour
// is placed, the hold is over, the phases are not built yet, and the hold
// ended less than kWorldLoadWindowMs ago.
[[nodiscard]] constexpr bool in_world_load(bool hooked, bool hold, bool phases_done, u64 hold_ended_ms,
                                           u64 now_ms) noexcept {
  return hooked && !hold && !phases_done && hold_ended_ms != 0 &&
         (now_ms > hold_ended_ms ? now_ms - hold_ended_ms : 0) < kWorldLoadWindowMs;
}

// The most workers a PC's memory lets compile at once.
[[nodiscard]] constexpr usize memory_cap(std::optional<u64> ram_gib) noexcept {
  // (A PC sold with n GiB reports a little under it: 31 for 32.)
  if (!ram_gib) return 8;
  return *ram_gib <= 16 ? 4 : *ram_gib <= 24 ? 6 : *ram_gib <= 32 ? 12 : *ram_gib <= 64 ? 16 : 24;
}
// How many workers make pipelines: three quarters of the logical processors,
// 2 to 24, capped by the memory.
[[nodiscard]] constexpr usize default_workers_for(usize logical, std::optional<u64> ram_gib) noexcept {
  const usize cpu = std::clamp<usize>(logical * 3 / 4, 2, 24);
  return std::max<usize>(std::min(cpu, memory_cap(ram_gib)), 2);
}
// How many while the title is held at its menu: one for each logical
// processor, up to 24 and to what the memory lets.
[[nodiscard]] constexpr usize hold_workers_for(usize logical, std::optional<u64> ram_gib) noexcept {
  return std::max(std::min(std::clamp<usize>(logical, 2, 24), memory_cap(ram_gib)),
                  default_workers_for(logical, ram_gib));
}
// LARP_PRELOAD_THREADS (or LARP_PRELOAD_CPU): low, medium, high, max or a
// number, one count for both; none if unset or unreadable.
[[nodiscard]] std::optional<usize> asked_workers(std::optional<std::string_view> value, usize logical);
// A failed start consumes a priority slot, never a steady worker. Pass
// each thread both its stable slot and its rank among successful starts.
template <class Spawn>
[[nodiscard]] usize start_workers(usize slots, Spawn&& spawn) {
  usize started = 0;
  for (usize slot = 0; slot < slots; ++slot)
    if (spawn(slot, started)) ++started;
  return started;
}
[[nodiscard]] constexpr bool leaves(usize rank, usize steady, bool holding) noexcept {
  return rank >= steady && !holding;
}
// The pipeline workers' stack size, if not the default: LARP_WORKER_STACK_MB
// (`0`: the default); unset, 64 MiB under Wine.
[[nodiscard]] std::optional<usize> worker_stack(std::optional<std::string_view> value, bool on_wine);
// LARP_PIPELINE_HOLD_PRIORITY=normal|below: whether the workers run at
// normal priority while the title is held at its menu.
[[nodiscard]] bool parse_raise_in_hold(std::optional<std::string_view> value);
[[nodiscard]] constexpr bool raised_now(bool holding, bool raise_in_hold) noexcept {
  return holding && raise_in_hold;
}

// Boost state per worker: unboosted, provisionally checking ownership under
// its lock, or raised to normal priority.
inline constexpr u8 kBoostNone = 0, kBoostChecking = 1, kBoostRaised = 2;
// The worker a thread waiting for a pipeline raises: the one making it
// (`maker`, its index plus one), unless it is made or past kBoostable.
[[nodiscard]] constexpr std::optional<usize> boost_target(u32 maker, bool made) noexcept {
  if (maker == 0 || made || usize{maker} - 1 >= kBoostable) return std::nullopt;
  return usize{maker} - 1;
}
// Raises a worker (`raise`) and marks it raised (`mark`), under its lock, if
// it is not marked yet and still makes the pipeline the raise is for
// (`still_making`): whether it raised it.
bool raise_marked(std::mutex& lock, std::atomic<u8>& mark, const std::function<bool()>& still_making,
                  const std::function<bool()>& raise);
// A worker's priority as it knows it after a pipeline: forgotten if a waiter
// raised it meanwhile.
[[nodiscard]] std::optional<bool> after_made(std::mutex& lock, std::atomic<u8>& mark, std::optional<bool> raised);
// Sets a worker's own priority (`set`, normal if true) to `want` for its
// next pipeline, unless it has it already as it knows it, or a waiter raised
// it. The priority it knows then.
[[nodiscard]] std::optional<bool> set_own_priority(std::mutex& lock, std::atomic<u8>& mark,
                                                   std::optional<bool> raised, bool want,
                                                   const std::function<void(bool)>& set);
// Raises a worker that just took `p` itself, if a draw asked for `p` before.
bool boost_on_pop(std::mutex& lock, std::atomic<u8>& mark, const Pending& p, const std::function<bool()>& raise);
// Raises the worker making `p` (`raise`, given its index), through its lock
// and mark: whether it did.
bool boost_maker_in(const Pending& p, std::span<std::mutex> locks, std::span<std::atomic<u8>> marks,
                    const std::function<bool(usize)>& raise);
// Gives up a pipeline's maker when the worker whose id it holds is done with
// it; left to another worker that took it since.
struct Making {
  std::atomic<u32>& slot;
  u32 id;
  Making(std::atomic<u32>& slot_in, u32 id_in) : slot(slot_in), id(id_in) {}
  Making(const Making&) = delete;
  Making& operator=(const Making&) = delete;
  ~Making() {
    u32 mine = id;
    slot.compare_exchange_strong(mine, 0);
  }
};

// LARP_LEAVE_OUT's hashes (with an optional 0x prefix), and its invalid entries.
[[nodiscard]] std::pair<std::vector<std::string>, std::vector<std::string>> parse_leave_out(
    std::optional<std::string_view> value);
// Whether LARP_PRELOAD's value asks for a preload run: 1, on, true or yes.
[[nodiscard]] bool preload_asked(std::optional<std::string_view> value);
// LARP_PRELOAD_FLUSH_S in seconds, kPreloadFlushS when unset or not a number.
[[nodiscard]] u64 flush_limit_s(std::optional<std::string_view> value);
// Whether a preload run leaves: the blob writer has none queued (and had a
// moment to be handed the last), or `limit` has passed.
[[nodiscard]] constexpr bool flushed(u64 queued, std::chrono::nanoseconds waited,
                                     std::chrono::nanoseconds limit) noexcept {
  return waited >= limit || (queued == 0 && waited >= std::min<std::chrono::nanoseconds>(std::chrono::seconds(1), limit));
}

// The makers' counts since the start.
struct Counts {
  u64 finished = 0, made_here = 0, kept_for_draws = 0, kept_compute = 0, released = 0;
  u64 created_graphics = 0, created_compute = 0, workers = 0, feeds = 0;
  u64 world_load_kept = 0, boosts = 0, quad_at_creation = 0;
};
[[nodiscard]] Counts counts() noexcept;
// Whether the listed pipelines are all queued.
[[nodiscard]] bool listed_queued() noexcept;
// Tests: the title gets its input once the queue has been empty this long
// (kHoldEmptyMs unless set).
void set_hold_empty_ms(u32 ms) noexcept;
// Tests: forgets the pipelines shared by key.
void forget_shared();

// A known address alone cannot keep the title alive during an unlimited
// pipeline wait. Publish it only after the feeder thread starts.
template <class Start>
[[nodiscard]] usize active_heartbeat(usize at, Start&& start) {
  return at != 0 && start() ? at : 0;
}

// A native wait request includes the first miss. The Rust comparison
// exercises its own historical one-miss policy with the same decision.
enum class MissPolicy : u8 { Wait, Once, Worker };
[[nodiscard]] constexpr MissPolicy native_miss_policy(bool worker) noexcept {
  return worker ? MissPolicy::Worker : MissPolicy::Wait;
}
[[nodiscard]] constexpr bool should_skip_wait_in_play(bool lasting, bool loaded, bool dropped_once,
                                                      MissPolicy policy) noexcept {
  return !lasting && loaded && (policy == MissPolicy::Worker || (policy == MissPolicy::Once && !dropped_once));
}
// LARP_ASYNC_PIPELINES: on for 1, true, yes or on (any case, trimmed).
[[nodiscard]] bool async_pipelines_asked(std::optional<std::string_view> value);
// Tests: the render phases built or not (wait_until_all_made sets it); the gameplay frame counters forgotten.
void set_phases_done(bool done) noexcept;
void forget_world_frames() noexcept;

// make.rs's `ready` over the calls `c` gives: the real ones (pipeline_make_win.cpp) or a test's. `c` has
// frame(), note_quad(key), note_drawn(key), start(p), wait_budget(), quad_variant_waits(),
// miss_policy(), waits_for_all(), wait_budgeted(p, frame, budget), wait_for(p, frame), wait(p, frame)
// and wait_lasting(p, frame); world_loaded() is the module's. With first_ask(key, made) too (Neo common/0001,
// pipeline_ahead.h) it is told of each first ask of a graphics pipeline.
template <class C>
const HostPipeline* ready_with(const std::shared_ptr<Pending>& p, C&& c) {
  constexpr auto relaxed = std::memory_order_relaxed;
  const u64 frame = c.frame();
  u64 not_asked = kNotAsked;
  if (p->asked.load(relaxed) == kNotAsked && p->asked.compare_exchange_strong(not_asked, frame, relaxed)) {
    // The next start makes the variant with its pipeline (listed).
    if (p->base != nullptr) c.note_quad(p->base->key());
    // The next start keeps it resident once made (drawn_before).
    if (!p->computes()) {
      c.note_drawn(p->key());
      if constexpr (requires { c.first_ask(p->key(), true); }) c.first_ask(p->key(), p->made.get() != nullptr);
    }
  }
  if (p->made.get() == nullptr) {
    c.start(p);
    // Deferring unused graphics at startup must not lose the first draw.
    // This takes precedence over budgeted misses and quad fallback.
    if (!p->computes() && c.profile_wait() && c.waits_for_all()) {
      c.wait_for(p, frame);
      const auto* completed = p->made.get();
      return completed ? completed->get() : nullptr;
    }
    // (In the Rust's order of the arguments: the two switches are read, and said, once.)
    const bool lasting = p->lasting();
    const bool dropped_once = p->dropped_once.load(relaxed);
    const std::optional<std::chrono::milliseconds> budget = c.wait_budget();
    const bool quad_waits = c.quad_variant_waits();
    const BudgetedWait how = budgeted_wait(lasting, p->base != nullptr, dropped_once, budget, quad_waits);
    switch (how.kind) {
      case BudgetedWait::SkipQuadVariant:
        // The draw falls back to the already-compiled base pipeline while
        // workers compile this variant in the background: nothing of the
        // frame's wait budget is spent.
        break;
      case BudgetedWait::Wait:
        c.wait_budgeted(p, frame, how.budget);
        // This pipeline has now lost a draw to the budget once; the next ask
        // waits in full, so an unknown one-time draw can only be lost once.
        if (p->made.get() == nullptr) p->dropped_once.store(true, relaxed);
        break;
      case BudgetedWait::DefaultPath:
        if (c.waits_for_all()) {
          // Never skip compute, lasting draws or initial world loading.
          const bool async_ok = should_skip_wait_in_play(p->lasting(), world_loaded(), p->dropped_once.load(relaxed),
                                                         c.miss_policy());
          if (async_ok)
            p->dropped_once.store(true, relaxed);
          else
            c.wait_for(p, frame);
        } else {
          c.wait(p, frame);
          if (p->made.get() == nullptr && p->lasting() && p->asked.load(relaxed) == frame) c.wait_lasting(p, frame);
        }
        break;
    }
  }
  const auto* host = p->made.get();
  return host != nullptr ? host->get() : nullptr;
}
}  // namespace detail

}  // namespace make

}  // namespace larp::gpu::pipeline

// Loading a prepared image as a real Windows module and binding it (port of
// larp-loader windows.rs, with the constants of lib.rs).
//
// The loader's job, in order: prepare() a patched copy of the image (see
// prepare.h); load() that copy as a real module; map the DLLs the title
// ships beside it the same way (load_title_dlls); bind every import through
// an ImportResolver, anything unresolved going to a stub that reports what
// was called; initialise the title's DLLs, then run TLS callbacks and the
// entry point on a thread with the stack size the image asks for. From then
// on every thread start and end is passed on to the attached images
// (threads.h).
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/platform.h"
#include "larp/loader/prepare.h"
#include "larp/loader/resolve.h"
#include "larp/loader/thunks.h"
#include "larp/pe/image.h"

namespace larp::loader {

// `DLL_PROCESS_ATTACH`, for TLS callbacks.
inline constexpr u32 kDllProcessAttach = 1;
// `DLL_PROCESS_DETACH`.
inline constexpr u32 kDllProcessDetach = 0;

struct MissingImport {
  std::string dll;
  std::string symbol;

  friend bool operator==(const MissingImport&, const MissingImport&) = default;
};

// Outcome of LoadedImage::bind_imports.
struct BindReport {
  usize hle = 0;
  usize host = 0;
  usize title = 0;
  std::vector<MissingImport> missing;
};

namespace detail {
struct MainState;
}

// The title's main thread, as LoadedImage::spawn_main started it. Move-only;
// destroying it without join() lets the thread run on.
class TitleThread {
 public:
  TitleThread() noexcept = default;
  TitleThread(TitleThread&& o) noexcept;
  TitleThread& operator=(TitleThread&& o) noexcept;
  TitleThread(const TitleThread&) = delete;
  TitleThread& operator=(const TitleThread&) = delete;
  ~TitleThread();

  // Waits for the thread: the entry point's result, or why a DLL of the
  // title could not be attached.
  [[nodiscard]] Result<u32> join() noexcept;

 private:
  friend class LoadedImage;
  void* handle_ = nullptr;
  std::shared_ptr<detail::MainState> state_;
};

// Why an address in an image could not be used for a hook.
struct SlotError {
  enum class Kind : u8 { OutsideImage, Misaligned, NotData, NotCode, Unwritable };
  Kind kind{};
  u32 rva = 0;
  u32 os = 0;  // Unwritable: the system's error code
  // The Rust's text: "{rva:#x} is outside the image", ...
  [[nodiscard]] std::string text() const;
  friend bool operator==(const SlotError&, const SlotError&) = default;
};

// A title image mapped into this process. A copy names the same mapping (no
// reference of its own): unload one copy only.
class LoadedImage {
 public:
  // For the loader itself and for tests: names a mapping without making one.
  // `backing` keeps alive whatever `info` points into.
  [[nodiscard]] static LoadedImage adopt(void* module, Path path, const pe::ImageInfo& info,
                                         std::shared_ptr<const void> backing = {});

  [[nodiscard]] uptr base() const noexcept { return reinterpret_cast<uptr>(module_); }
  // Parsed from the original image (imports, entry point, TLS callbacks).
  [[nodiscard]] const pe::ImageInfo& info() const noexcept { return info_; }
  [[nodiscard]] const Path& path() const noexcept { return path_; }

  // Address of an export of the image, if it has one by that name (Rust's
  // `export`, a keyword here).
  [[nodiscard]] std::optional<uptr> export_address(std::string_view name) const noexcept;
  // Address of an export, by name or ordinal.
  [[nodiscard]] std::optional<uptr> export_symbol(const pe::ImportSymbol& symbol) const noexcept;

  // Fills every IAT slot of the image. Each import goes to `resolver`;
  // whatever it cannot resolve gets an unimplemented-import stub that
  // behaves according to `policy`.
  [[nodiscard]] Result<BindReport> bind_imports(const resolve::ImportResolver& resolver,
                                                thunks::UnimplementedPolicy policy) const noexcept;

  // The IAT slot (RVA) of the import of a DLL whose name holds `dll` (any
  // case) and whose symbol name holds `symbol`, and the address it was bound
  // to; nullopt if the image has no such import.
  [[nodiscard]] std::optional<std::pair<u32, uptr>> bound_import(std::string_view dll,
                                                                 std::string_view symbol) const noexcept;

  // Puts `hook` in the IAT slot bound_import finds, once imports are bound;
  // returns what the slot held (the function to call on). nullopt if the
  // image has no such import. The title must not run yet.
  [[nodiscard]] Result<std::optional<uptr>> hook_import(std::string_view dll, std::string_view symbol,
                                                        uptr hook) const noexcept;

  // The address of the code at `rva`, in a code section.
  [[nodiscard]] std::expected<uptr, SlotError> code_address(u32 rva) const noexcept;
  // The pointer in the slot at `rva` (8-byte aligned, in a data section),
  // read before a hook is placed there. No title thread may run yet, and
  // the slot's page must be readable.
  [[nodiscard]] std::expected<uptr, SlotError> read_pointer(u32 rva) const noexcept;
  // Puts `pointer` in the slot at `rva`, for a hook placed before the title
  // runs. No title thread may run yet.
  [[nodiscard]] std::expected<void, SlotError> write_pointer(u32 rva, uptr pointer) const noexcept;

  // Calls the image's TLS callbacks with `reason` (e.g. kDllProcessAttach).
  // Runs title code. Imports must be bound first.
  void run_tls_callbacks(u32 reason) const noexcept;

  // Initialises a DLL as the Windows loader would: its TLS callbacks, then
  // `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every thread
  // start and end (see threads.h). Runs title code. Imports must be bound
  // first, and the DLLs this one depends on attached.
  [[nodiscard]] Result<void> attach() const noexcept;

  // `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
  // `DllMain`); the image hears of no more threads. Runs title code. The
  // image must have been attached (or its attach failed), and no other
  // thread may be using it.
  void detach() const noexcept;

  // Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
  // the image is a DLL with an entry point, its `DllMain`, whose result is
  // returned. `reserved` is the entry points' third argument. Loader
  // internal (threads.h uses it). Runs title code; imports must be bound.
  std::optional<i32> notify(u32 reason, bool dll_main, void* reserved) const noexcept;

  // Starts the title: on a new thread with the stack size from the image
  // header, attaches `dlls` in order (see attach), runs the image's TLS
  // callbacks (`DLL_PROCESS_ATTACH`), then its original entry point.
  // `on_start` runs first on that thread, before any title code. Returns
  // the thread so the caller can join it. Runs title code. Imports of the
  // image and of `dlls` must be bound.
  [[nodiscard]] static Result<TitleThread> spawn_main(std::shared_ptr<const LoadedImage> image,
                                                      std::vector<std::pair<std::string, LoadedImage>> dlls,
                                                      void (*on_start)()) noexcept;

  // Unmaps the image. No title code may be running or run later, and no
  // pointer into the image may be used afterwards.
  void unload() noexcept;

  // Whether [rva, rva + len) lies in one section, and then whether that
  // section is code.
  [[nodiscard]] std::optional<bool> in_code(u32 rva, u32 len) const noexcept;

 private:
  LoadedImage() noexcept = default;
  void tls_callbacks(u32 reason, void* reserved) const noexcept;
  [[nodiscard]] std::expected<volatile u64*, SlotError> pointer_slot(u32 rva) const noexcept;
  // Protects and restores each slot on its own: import tables can sit in
  // sections with different protections (delay-load tables in `.didat`).
  [[nodiscard]] Result<void> write_slots(std::span<const std::pair<u32, uptr>> slots) const noexcept;

  void* module_ = nullptr;  // the HMODULE (the base address)
  Path path_;
  pe::ImageInfo info_;
  std::shared_ptr<const void> backing_;  // what `info_` points into, when the loader read the file itself
};

// A title DLL: its lower-case file name, and its mapping.
using TitleDll = std::pair<std::string, LoadedImage>;
// Which DLL names (lower case) are the title's to provide.
using Wanted = std::function<bool(std::string_view)>;

// Writes the prepared copy into `dir` and maps it with the Windows loader.
// `dir` receives derived game data, so it must be outside the repository.
// What `prepared.info` points into (the original bytes, the arena) must
// outlive the image and every copy of it.
[[nodiscard]] Result<LoadedImage> load(const PreparedImage& prepared, const Path& dir) noexcept;

// Maps the DLLs the title ships in `title_dir` that `main` imports, directly
// or through each other, in initialisation order (dependencies first). Only
// DLL names `wanted` accepts are considered, so DLLs the host or our runtime
// provide stay with them. Imports are not bound.
[[nodiscard]] Result<std::vector<TitleDll>> load_title_dlls(const pe::ImageInfo& main, const Path& title_dir,
                                                            const Path& cache_dir, const Wanted& wanted) noexcept;

// Maps the DLL `name` from `title_dir` like load_title_dlls does, with the
// title DLLs it imports (dependencies first, `name` last); empty if `wanted`
// refuses it or the folder has no such file. For DLLs a title loads itself;
// `wanted` must refuse those already mapped.
[[nodiscard]] Result<std::vector<TitleDll>> load_title_dll(std::string_view name, const Path& title_dir,
                                                           const Path& cache_dir, const Wanted& wanted) noexcept;

// Resolves through `inner`, then through the exports of the title's DLLs.
class WithTitleDlls final : public ::larp::resolve::ImportResolver {
 public:
  WithTitleDlls(const ::larp::resolve::ImportResolver& inner, std::span<const TitleDll> dlls) noexcept
      : inner_(inner), dlls_(dlls) {}

  [[nodiscard]] ::larp::resolve::Resolution resolve(std::string_view dll,
                                                    const pe::ImportSymbol& symbol) const override;

 private:
  const ::larp::resolve::ImportResolver& inner_;
  std::span<const TitleDll> dlls_;
};

}  // namespace larp::loader

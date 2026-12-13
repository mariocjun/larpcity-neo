# LarpCity Neo

LarpCity Neo is an experimental C++ compatibility layer for Windows. Use your own game files. This repository includes no game content and has no affiliation with the game's developer or publisher.

## Test 11

Choose the **Windows AMD** or **Windows NVIDIA** FULL package on the [releases page](https://github.com/larpcity/larpcity-neo/releases). Extract it into a new folder. Keep your existing saves and configuration backed up. Both packages use the C++ GPU layer and shader translator. Test 10 remains available for comparison.

Test 11 includes fixes for pipeline preparation, buffer lifetime, input, audio decoding and frame generation. Some driver hangs and visual issues remain under investigation. If a problem persists, include the exact build, GPU and driver, how to reproduce it, and the log and crash text from the same run. Review files for personal information before sharing them. Keep memory dumps private.

### Changes since Test 10

- **Controls.** Neo uses the [keyboard and mouse layout](config/controls.ini) when it finds no user file. To customize it, copy the template to the launcher folder as `controls.ini`. Keep your existing file if you have one. F10 shows whether keyboard driving is active and which settings the renderer can apply. On the Untested page, you can switch off five shadow effects together. This changes image quality and requires a manual selection.
- **Launcher language.** The optional Windows launcher follows the Windows display language. It uses Simplified Chinese for zh-CN, zh-SG and zh-Hans, and English otherwise. Use `LarpNeo.exe --launcher-language zh-CN` or `--launcher-language en` to choose a language for one run. The default is `auto`. The game, F9 and F10 panels, release notes, raw diagnostic output and saved settings keep their original values.
- **Pipeline preparation.** [Optional history reuse](tools/pipeline_seed.md) can prepare related mesh states before first use. The offline tool can also make a plan from an earlier wait log and matching local history. Prediction is off by default. It can add startup time and memory use and still miss a pipeline.
- **First use of a pipeline.** Both packages set `pipeline_misses = wait` in `options.ini` so a missing graphics pipeline can hold the frame until it is ready. The optional `worker` setting can omit affected draws while the pipeline compiles during play. This can cause visible gaps. Use `wait` for a visual comparison.
- **Texture sampling.** When a shader supplies a minimum mip level, the translator preserves it when deriving an explicit level from cube gradients or from vertex and mesh samples.
- **Crash reports.** GPU removal reports distinguish auxiliary command lists from the primary list. A match identifies a possible owner. It does not prove which command caused a fault.
- **Graphics.** The C++ renderer checks device format support, clears retired descriptors and orders graphics queue work with presentation. Neo uses SDK-compatible shader metadata on AMD and Intel, and when a device reports both an NVIDIA vendor ID and support for 64-lane waves. When a mesh exceeds the SDK output limit, Neo can remove fields that the matching pixel shader never reads. When the inputs for frame generation are invalid, Neo presents the original frame. Driver hangs remain under investigation.
- **Audio.** The XMA decoder preserves queued input order across refills and handles a frame split across two queued packets when their lengths match. The decoder holds audio allocations through completion. Convolution ignores non-finite input and the optional DSP worker records a ticket before publishing each command. The decoder checks its input and output buffers. A bad pitch value can no longer carry over into the next converted packet. Timing logs count commands that take longer than one 256-frame interval at 48 kHz. Audio dropouts remain under investigation.
- **Diagnostics.** [Pass timing](tools/neo_pass_report.py) and [memory reports](tools/neo_perf_report.py) help separate startup memory pressure from time spent on the GPU. Diagnostics distinguish process commit, working set and remaining system commit. Sampled pipeline waits now identify the frame and separate the waiting thread’s driver calls from cumulative totals. Device removal reports distinguish a missing progress counter from a recorded zero and flag repeated command list indices. If a crash leaves a `.partial` file, use the matching text report. Review logs for personal information before sharing. Keep memory dumps private.

<details>
<summary>Development settings for comparisons</summary>

These settings apply to the development source. Change one setting at a time and record the GPU, driver and cache state. Leave the variable unset to restore its default.

| Environment setting | What to compare |
| --- | --- |
| `LARP_NEO_GEOMETRY_WHOLE=1` | Try whole streamed geometry buffers on cards with at least 14 GiB of dedicated memory. Neo checks the current budget and can fall back to tiled allocation. This can increase memory use. |
| `LARP_SHADER_OPT=grouped` | Group translation retries for complex shaders. Compare preparation time with equivalent caches. |
| `LARP_HEAP_FIRST_LANE=1` | On AMD only, try using one lane for uniform pixel shader descriptor indices. Check for missing textures, flicker and changes in frame time. |
| `LARP_D3D12_DRED=1` | Request Direct3D breadcrumbs and page fault information before device creation. Use this for a device loss report. Recording can affect performance. |
| `LARP_DXIL_LAYOUT=original` | Compare the previous shader metadata on AMD, Intel or a device reporting NVIDIA with a maximum wave size of 64. |
| `LARP_NO_LIVE_QUADS=all` | Discard pixels early. This is the default on native Windows with Intel graphics. Use `0` to disable it or a comma-separated list of 16-digit hexadecimal program hashes to target specific programs. Compare foliage and cutout edges. |
| `LARP_COMMITTED_GUARD=1` | Read committed triangle data only for a triangle hit. Native Windows on Intel enables this by default. Use `0` to compare. |
| `LARP_EXPOSURE_WAIT=1` | Order the histogram and metering passes. Intel defaults to both waits on native Windows and the histogram wait under Wine. Use `0` to disable both. |
| `LARP_D3D12_DRED_NUMERIC=1` | With `LARP_D3D12_DRED=1`, omit object names from the device removal diagnostic block. Other parts of the log can still contain personal information. |
| `LARP_FRAME_INTERVALS=1` | Log title frame intervals, intervals between successful swap chain present returns and time spent creating NGX features. CPU timestamps do not measure display scanout. |
| `LARP_NEO_EPOCH_WATCH=1` | Try the two-level map for tracking writes to memory pages. It can speed up dense synthetic workloads and use more memory for sparse writes. Check both time and memory use. |
| `LARP_OPT_RECORD_PRIORITY=ab` | Compare command recording with and without a priority change in alternating windows. Neo restores the saved priorities of eligible workers between windows. Use [the performance report](tools/neo_perf_report.py) to compare complete pairs. |

</details>

### Contributors to this update

Thanks to the authors of these 42 pull requests. The table describes the changes we carried into the C++ implementation.

| PR | Contributor | What landed |
| --- | --- | --- |
| [#305](https://github.com/larpcity/larpcity-neo/pull/305) | [Habluer](https://github.com/Habluer) | Recognize a loaded ViceHook host when the build omits the ASI host list. Keep an explicit empty list effective. |
| [#312](https://github.com/larpcity/larpcity-neo/pull/312) | [jfm1894](https://github.com/jfm1894) | Locate Streamline in configured folders before the C++ renderer starts. |
| [#280](https://github.com/larpcity/larpcity-neo/pull/280) | [RedactedMule](https://github.com/RedactedMule) | Cover reopening a storage writer in either test order using an isolated store. Production initialization stays unchanged. |
| [#313](https://github.com/larpcity/larpcity-neo/pull/313) | [jfm1894](https://github.com/jfm1894) | Update the frame clock when the cap changes and preserve elapsed time on repeated requests. |
| [#264](https://github.com/larpcity/larpcity-neo/pull/264) | [leixner](https://github.com/leixner) | Serialize graphics queue work and presentation while leaving independent queues available. |
| [#320](https://github.com/larpcity/larpcity-neo/pull/320) | [jfm1894](https://github.com/jfm1894) | Check which typed buffer formats the active device supports. |
| [#311](https://github.com/larpcity/larpcity-neo/pull/311) | [jfm1894](https://github.com/jfm1894) | Clear retired staging descriptors before reusing their slots. |
| [#274](https://github.com/larpcity/larpcity-neo/pull/274) | [leixner](https://github.com/leixner) | Add an opt-in path for whole geometry buffers with budget checks and a tiled fallback. |
| [#85](https://github.com/larpcity/larpcity-neo/pull/85) | [jfm1894](https://github.com/jfm1894) | Share the title shutdown state with the audio hook. |
| [#292](https://github.com/larpcity/larpcity-neo/pull/292) | [jfm1894](https://github.com/jfm1894) | Report audio device loss and recovery only during playback. |
| [#11](https://github.com/larpcity/larpcity-neo/pull/11) | [VazirAPI](https://github.com/VazirAPI) | Keep callhook test targets distinct when the linker folds identical functions. Test 3 already included the change. This merge restores the original commit to the history. |
| [#126](https://github.com/larpcity/larpcity-neo/pull/126) | [jfm1894](https://github.com/jfm1894) | Keep APU memory alive through decoding and check the bounds of completion writes. |
| [#104](https://github.com/larpcity/larpcity-neo/pull/104) | [jfm1894](https://github.com/jfm1894) | Replace non-finite convolution samples with silence before they enter the audio delay line. |
| [#349](https://github.com/larpcity/larpcity-neo/pull/349) | [Assaf112](https://github.com/Assaf112) | Check arena sizes, alignment and arithmetic before allocating memory. |
| [#350](https://github.com/larpcity/larpcity-neo/pull/350) | [Assaf112](https://github.com/Assaf112) | Return no overlaps for empty or reversed interval queries. |
| [#351](https://github.com/larpcity/larpcity-neo/pull/351) | [al-elessar](https://github.com/al-elessar) | Update the legacy AMD settings example. The common example and compile-time vendor checks were also fixed independently. |
| [#189](https://github.com/larpcity/larpcity-neo/pull/189) | [leixner](https://github.com/leixner) | Exercise XMA packet parsing, decoder resets, stream continuation and truncated input in twelve tests. |
| [#279](https://github.com/larpcity/larpcity-neo/pull/279) | [RedactedMule](https://github.com/RedactedMule) | Wait for the relay to enter its settling period and isolate the DSP worker tests from earlier activity. |
| [#84](https://github.com/larpcity/larpcity-neo/pull/84) | [jfm1894](https://github.com/jfm1894) | Warn about limited Windows commit space. Neo compares the measured limit and remaining headroom, and still checks scheduling on the actual adapter. |
| [#89](https://github.com/larpcity/larpcity-neo/pull/89) | [jfm1894](https://github.com/jfm1894) | Read the processor’s rated frequency from Windows and identify when the registry supplies the fallback value. |
| [#100](https://github.com/larpcity/larpcity-neo/pull/100) | [jfm1894](https://github.com/jfm1894) | Keep cache paths absolute and trim whitespace around log levels. |
| [#307](https://github.com/larpcity/larpcity-neo/pull/307) | [Habluer](https://github.com/Habluer) | Prefer English Windows error text in reference comparisons when available. |
| [#129](https://github.com/larpcity/larpcity-neo/pull/129) | [jfm1894](https://github.com/jfm1894) | Bound reads when recording a crash report. |
| [#352](https://github.com/larpcity/larpcity-neo/pull/352) | [mariocjun](https://github.com/mariocjun) | Add an opt-in two-level map for tracking writes to memory pages. |
| [#91](https://github.com/larpcity/larpcity-neo/pull/91) | [jfm1894](https://github.com/jfm1894) | Keep overflowing item counts out of chunked file reads. |
| [#92](https://github.com/larpcity/larpcity-neo/pull/92) | [jfm1894](https://github.com/jfm1894) | Check the number of blobs before accepting a new save manifest. Existing saves stay readable. |
| [#93](https://github.com/larpcity/larpcity-neo/pull/93) | [jfm1894](https://github.com/jfm1894) | Clear stale result pointers when network policy denies a lookup. |
| [#236](https://github.com/larpcity/larpcity-neo/pull/236) | [RedactedMule](https://github.com/RedactedMule) | Give draw tests their own hooks, even when run individually. |
| [#249](https://github.com/larpcity/larpcity-neo/pull/249) | [RedactedMule](https://github.com/RedactedMule) | Restore mock devices and clear ray-tracing state between tests. |
| [#278](https://github.com/larpcity/larpcity-neo/pull/278) | [RedactedMule](https://github.com/RedactedMule) | Mark table fill complete in the GPU porting guide and its generator. |
| [#184](https://github.com/larpcity/larpcity-neo/pull/184) | [Doctordefector](https://github.com/Doctordefector) | Compare frame times in adjacent windows of the same run, grouped by the active setting. |
| [#169](https://github.com/larpcity/larpcity-neo/pull/169) | [maple-quartz18](https://github.com/maple-quartz18) | Let users turn five shadow effects off together from the F10 menu. |
| [#227](https://github.com/larpcity/larpcity-neo/pull/227) | [leixner](https://github.com/leixner) | Compare recording thread priorities in alternating windows with `LARP_OPT_RECORD_PRIORITY=ab`. Restore the saved priorities between windows. |
| [#353](https://github.com/larpcity/larpcity-neo/pull/353) | [al-elessar](https://github.com/al-elessar) | Read and write pipeline cache entries with long Windows paths. |
| [#356](https://github.com/larpcity/larpcity-neo/pull/356) | [Assaf112](https://github.com/Assaf112) | Check Opus decoder handles and buffers in the optional wrapper. Neo also checks the same inputs in its C++ decoder. |
| [#325](https://github.com/larpcity/larpcity-neo/pull/325) | [LiquidChrist](https://github.com/LiquidChrist) | Preserve the integer clamps in one compute shader implicated in an AMD driver crash. The safeguard also applies when a generic C++ build selects AMD. |
| [#212](https://github.com/larpcity/larpcity-neo/pull/212) | [al-elessar](https://github.com/al-elessar) | Validate export tables when reading a D3D12 SDK version. |
| [#275](https://github.com/larpcity/larpcity-neo/pull/275) | [Excaliburcccc](https://github.com/Excaliburcccc) | Add an optional Simplified Chinese interface for the Windows launcher. |
| [#121](https://github.com/larpcity/larpcity-neo/pull/121) | [RedactedMule](https://github.com/RedactedMule) | Track candidate skin texture bindings for debug reports. This does not change how faces render. |
| [#369](https://github.com/larpcity/larpcity-neo/pull/369) | [Assaf112](https://github.com/Assaf112) | Check flat map capacity arithmetic before growing. |
| [#370](https://github.com/larpcity/larpcity-neo/pull/370) | [Assaf112](https://github.com/Assaf112) | Preserve descriptor table tracking at the address limit. |
| [#377](https://github.com/larpcity/larpcity-neo/pull/377) | [popcoinm8-stack](https://github.com/popcoinm8-stack) | Wait for steady inputs before resuming Streamline frame generation after a gap. Independently identified the missing gameplay meter callbacks and supplied regression coverage. |

For two compute shaders that reuse the same lanes for different values, the translator now retries a refused conversion only when it can match the saved masks to their restores. This adapts work by Bruno Magalhães in [upstream #432](https://github.com/larpcity/larp/pull/432) and rufi in [upstream #5459](https://github.com/larpcity/larp/pull/5459).

[mariocjun](https://github.com/mariocjun) identified the meter callback in [#346](https://github.com/larpcity/larpcity-neo/pull/346) that now drives the recording priority comparison.

The Intel changes adapt upstream work from MaxiMaster3557, gamingwithhomie and Dyll-Dot on exposure ordering, ray queries and early pixel discard (`cbbd4f196`, `8c870864e`, `55edfe65`, `b69ac242c`, `0ecb14e51`).

[al-elessar](https://github.com/al-elessar) traced the startup behavior reported by Habluer in [#300](https://github.com/larpcity/larpcity-neo/issues/300) and vitalik6243 in [#304](https://github.com/larpcity/larpcity-neo/issues/304).

The optional AMD pixel shader change adapts work by dana (upstream `e63f5f133`) and iceboerg00 (`larp-amd` commit `5d7f95f`).

### Earlier development merges

Thanks to [al-elessar](https://github.com/al-elessar), [DuckCaller](https://github.com/DuckCaller), [Habluer](https://github.com/Habluer), [jfm1894](https://github.com/jfm1894), [leixner](https://github.com/leixner), [mariocjun](https://github.com/mariocjun) and [starmrgamer123-hub](https://github.com/starmrgamer123-hub) for the fixes and tests below. See the [Test 10 credits](#test-10-credits) for earlier work.

The earlier [development snapshot](https://github.com/larpcity/larpcity-neo/commit/336f30b2ac50716e7fcab036d7a6c41da6617d14) already included the fixes in the next five tables. Of those 52 merges, 50 preserved the reviewed files and brought the original commits into the project history. [#114](https://github.com/larpcity/larpcity-neo/pull/114) and [#201](https://github.com/larpcity/larpcity-neo/pull/201) added more tests. The tables show which parts of each proposal we used. We closed [#341](https://github.com/larpcity/larpcity-neo/pull/341#issuecomment-7672517863) with credit for two compiler changes.

<details>
<summary>Controls and settings (10)</summary>

| PR | Contributor | What landed |
| --- | --- | --- |
| [#123](https://github.com/larpcity/larpcity-neo/pull/123) | [jfm1894](https://github.com/jfm1894) | Keep mouse triggers active in the vehicle radial menu. |
| [#132](https://github.com/larpcity/larpcity-neo/pull/132) | [al-elessar](https://github.com/al-elessar) | Trim Unicode whitespace around keys and values in `controls.ini`. |
| [#209](https://github.com/larpcity/larpcity-neo/pull/209) | [al-elessar](https://github.com/al-elessar) | Use a saved F10 setting when the startup variable is blank. |
| [#284](https://github.com/larpcity/larpcity-neo/pull/284) | [jfm1894](https://github.com/jfm1894) | Keep brief button presses between input polls and expire stale presses. |
| [#285](https://github.com/larpcity/larpcity-neo/pull/285) | [jfm1894](https://github.com/jfm1894) | Respect directional mouse bindings without adding an unintended click. |
| [#286](https://github.com/larpcity/larpcity-neo/pull/286) | [jfm1894](https://github.com/jfm1894) | Restore controller input when a stick is still held after closing F10. |
| [#287](https://github.com/larpcity/larpcity-neo/pull/287) | [jfm1894](https://github.com/jfm1894) | Send mouse motion to the most recently started stick drag. |
| [#288](https://github.com/larpcity/larpcity-neo/pull/288) | [jfm1894](https://github.com/jfm1894) | Clear drags on F10 and suppress shortcut keys until release. |
| [#289](https://github.com/larpcity/larpcity-neo/pull/289) | [jfm1894](https://github.com/jfm1894) | Preserve punctuation and comment characters in quoted settings paths. |
| [#306](https://github.com/larpcity/larpcity-neo/pull/306) | [Habluer](https://github.com/Habluer) | Read UTF-8 switch values and fall back to the Windows code page for older files. |

</details>

<details>
<summary>Startup and diagnostics (7)</summary>

| PR | Contributor | What landed |
| --- | --- | --- |
| [#114](https://github.com/larpcity/larpcity-neo/pull/114) | [al-elessar](https://github.com/al-elessar) | Name confirmed callers from the call site, preserve fault addresses and compare a live caller with the Windows stack trace. |
| [#115](https://github.com/larpcity/larpcity-neo/pull/115) | [al-elessar](https://github.com/al-elessar) | Recognize help after subcommands and reject flags in place of executable names. |
| [#208](https://github.com/larpcity/larpcity-neo/pull/208) | [al-elessar](https://github.com/al-elessar) | Check the active settings directory when locating controls for diagnostics. |
| [#268](https://github.com/larpcity/larpcity-neo/pull/268) | [al-elessar](https://github.com/al-elessar) | Look up the NVIDIA profile by the original executable path. |
| [#291](https://github.com/larpcity/larpcity-neo/pull/291) | [jfm1894](https://github.com/jfm1894) | Report hardware scheduling support and state for each adapter. |
| [#295](https://github.com/larpcity/larpcity-neo/pull/295) | [jfm1894](https://github.com/jfm1894) | Warn when the driver and runtime disagree on the vendor of the same physical adapter. |
| [#322](https://github.com/larpcity/larpcity-neo/pull/322) | [jfm1894](https://github.com/jfm1894) | Stop retrying unsupported DLSS creation while allowing retries after temporary failures. |

</details>

<details>
<summary>Storage and memory (12)</summary>

| PR | Contributor | What landed |
| --- | --- | --- |
| [#94](https://github.com/larpcity/larpcity-neo/pull/94) | [jfm1894](https://github.com/jfm1894) | Release queued writes if the cache file cannot open. |
| [#97](https://github.com/larpcity/larpcity-neo/pull/97) | [jfm1894](https://github.com/jfm1894) | Reserve disk space for cache data and index writes together. |
| [#258](https://github.com/larpcity/larpcity-neo/pull/258) | [leixner](https://github.com/leixner) | Register GPU copies before other threads can mark them dirty. |
| [#260](https://github.com/larpcity/larpcity-neo/pull/260) | [leixner](https://github.com/leixner) | Preserve pending writes when a read unlock or an invalid range shares their address. |
| [#270](https://github.com/larpcity/larpcity-neo/pull/270) | [leixner](https://github.com/leixner) | Keep the mapped shifts buffer alive with its table. |
| [#271](https://github.com/larpcity/larpcity-neo/pull/271) | [leixner](https://github.com/leixner) | Retire released copies after dropping the table lock. |
| [#272](https://github.com/larpcity/larpcity-neo/pull/272) | [leixner](https://github.com/leixner) | Publish the CPU address, size and GPU address together for streamed buffers. |
| [#309](https://github.com/larpcity/larpcity-neo/pull/309) | [mariocjun](https://github.com/mariocjun) | Extend Test 10 coverage for resources awaiting GPU completion. |
| [#310](https://github.com/larpcity/larpcity-neo/pull/310) | [mariocjun](https://github.com/mariocjun) | Extend Test 10 placement tests with dense overlaps and timing checks. |
| [#331](https://github.com/larpcity/larpcity-neo/pull/331) | [mariocjun](https://github.com/mariocjun) | Fix a queued remap waiting on its own reader in `on_gap` and add a regression. The page directory is unchanged. |
| [#343](https://github.com/larpcity/larpcity-neo/pull/343) | [mariocjun](https://github.com/mariocjun) | Check growth and placement for overflow. The streaming policy is unchanged. |
| [#346](https://github.com/larpcity/larpcity-neo/pull/346) | [mariocjun](https://github.com/mariocjun) | Guard heap size rounding and contribute to optional ray tracing counters. Keep the existing heap and priority defaults. |

</details>

<details>
<summary>Shaders, textures and pipelines (12)</summary>

| PR | Contributor | What landed |
| --- | --- | --- |
| [#29](https://github.com/larpcity/larpcity-neo/pull/29) | [DuckCaller](https://github.com/DuckCaller) | Use static tables for MSVC compatibility in the shader comparison tool. |
| [#201](https://github.com/larpcity/larpcity-neo/pull/201) | [leixner](https://github.com/leixner) | Extend texture layout tests to cover volume mips, padded rows and partially resident data. |
| [#206](https://github.com/larpcity/larpcity-neo/pull/206) | [leixner](https://github.com/leixner) | Test pipeline cache names and manifest updates across sampler generations. |
| [#210](https://github.com/larpcity/larpcity-neo/pull/210) | [leixner](https://github.com/leixner) | Spread descriptor checks across frames and release detached views outside the locks. |
| [#252](https://github.com/larpcity/larpcity-neo/pull/252) | [leixner](https://github.com/leixner) | Validate texture readback footprints, including depth slices. |
| [#254](https://github.com/larpcity/larpcity-neo/pull/254) | [leixner](https://github.com/leixner) | Limit texture copy ranges and stream indices to valid bounds. |
| [#256](https://github.com/larpcity/larpcity-neo/pull/256) | [leixner](https://github.com/leixner) | Bound texture layout updates and combine uniform ranges. |
| [#317](https://github.com/larpcity/larpcity-neo/pull/317) | [jfm1894](https://github.com/jfm1894) | Refresh the layout before the first texture copy after alias reuse. |
| [#327](https://github.com/larpcity/larpcity-neo/pull/327) | [mariocjun](https://github.com/mariocjun) | Precompute shader opcode names and control flow properties. |
| [#328](https://github.com/larpcity/larpcity-neo/pull/328) | [mariocjun](https://github.com/mariocjun) | Use precomputed swizzle tables and direct column offsets in the checked texture loops. |
| [#341](https://github.com/larpcity/larpcity-neo/pull/341) | [starmrgamer123-hub](https://github.com/starmrgamer123-hub) | Cache conditional expressions with a compact node table and improve scalar interning and lookup. [Closed with credit for these two changes](https://github.com/larpcity/larpcity-neo/pull/341#issuecomment-7672517863). |
| [#345](https://github.com/larpcity/larpcity-neo/pull/345) | [mariocjun](https://github.com/mariocjun) | Add synthetic shader bitcode cases alongside the existing NVIDIA saturation tests. |

</details>

<details>
<summary>Ray tracing, rendering and synchronization (6)</summary>

| PR | Contributor | What landed |
| --- | --- | --- |
| [#223](https://github.com/larpcity/larpcity-neo/pull/223) | [leixner](https://github.com/leixner) | Add an opt-in path for mapped ray tracing counters with a fallback if allocation fails. |
| [#276](https://github.com/larpcity/larpcity-neo/pull/276) | [leixner](https://github.com/leixner) | Order acceleration structure copies when destinations or position buffers are reused. |
| [#277](https://github.com/larpcity/larpcity-neo/pull/277) | [leixner](https://github.com/leixner) | Synchronize conflicting acceleration structure accesses across queues. |
| [#315](https://github.com/larpcity/larpcity-neo/pull/315) | [jfm1894](https://github.com/jfm1894) | Check packed geometry reads and aligned offsets while keeping existing position handling. |
| [#330](https://github.com/larpcity/larpcity-neo/pull/330) | [jfm1894](https://github.com/jfm1894) | Validate global barrier access masks. |
| [#339](https://github.com/larpcity/larpcity-neo/pull/339) | [starmrgamer123-hub](https://github.com/starmrgamer123-hub) | Bound fog tile writes and check inline ray intervals on AMD. Includes the [upstream fog fix](https://github.com/larpcity/larp/pull/2998) by [geektechniquestudios](https://github.com/geektechniquestudios). |

</details>

## Test 10 downloads

[Download a FULL package for AMD or NVIDIA](https://github.com/larpcity/larpcity-neo/releases/tag/neo-t10). Both builds use the C++ renderer and shader translator. The loader, system services and launcher are C++ as well. Opus decoding and memory allocation use libopus and mimalloc. The Rust graphics backend is optional in the source tree and disabled in both packages.

The AMD build uses AMD thread placement, device checks and matching replacement shaders. The legacy Anti-Lag 2 integration is unavailable. Experimental shader optimizations remain off by default.

### Changes in Test 10

- Ray-tracing builds now check the available destination range before recording. A build that cannot fit is skipped and logged. Missing geometry is possible if this happens.
- AMD preserves integer clamp calls in one compute shader implicated in startup crashes. The shader stays enabled. Validation on Radeon hardware is pending.
- Pipeline preparation avoids repeated decoding. Worker crash reports distinguish cached work from fresh compilation. Storage and graphics lifetime fixes address premature resource reuse.
- Start with defaults. Leave asynchronous pipelines and fast streaming off when investigating visual problems or crashes. A changed shader may need recompilation.

### Test 10 credits
- [jfm1894](https://github.com/jfm1894) contributed GPU resource retention [#316](https://github.com/larpcity/larpcity-neo/pull/316), storage file ownership [#111](https://github.com/larpcity/larpcity-neo/pull/111), real-time storage scheduling [#95](https://github.com/larpcity/larpcity-neo/pull/95) and async callback lifetime [#119](https://github.com/larpcity/larpcity-neo/pull/119).
- [Logan1h](https://github.com/Logan1h) contributed worker scratch reuse and direct reads into transient mip buffers [#79](https://github.com/larpcity/larpcity-neo/pull/79). This build limits retained scratch to 1 MiB per buffer.
- [mariocjun](https://github.com/mariocjun) contributed slab placement lifetime and heap reference fixes [#309](https://github.com/larpcity/larpcity-neo/pull/309) and faster alias heap placement [#310](https://github.com/larpcity/larpcity-neo/pull/310). This build keeps reference placement by default and makes tighter packing optional.
- [jfm1894](https://github.com/jfm1894) contributed ray-tracing update checks and ordering in [#314](https://github.com/larpcity/larpcity-neo/pull/314).
- DixonEurAnoos provided the original upstream destination-range patch, adapted here for the C++ recorder.
- [LiquidChrist](https://github.com/larpcity/larpcity-neo/issues/324#issuecomment-7662293328) isolated the AMD compute shader and tested the workaround in #324.

### Install Test 10

1. Check the ZIP against its matching SHA-256 file. Extract into a new folder separate from earlier installs and your game files.
2. Open `LarpNeo` and run `configure.cmd` to select your files.
3. Start `LarpNeo.exe` or use `series-x.cmd` or `series-s.cmd`. Initial shader compilation can take 30 minutes or longer. Loading cached pipelines on later starts also takes time.

Keep the original installation and saves. For regular releases see [LarpCity](https://github.com/larpcity/larp/releases).

## Build the development source

Use an x64 Native Tools command prompt for Visual Studio 2022 with MSVC 14.44 or newer, a Windows SDK, CMake 3.28 or newer and Ninja. Run from the repository root. The native presets and the commands below use C++ and need no Cargo toolchain. Choose the section for your adapter. Use a separate build directory for each configuration.

### NVIDIA

```bat
cmake -S . -B build/nvidia -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLARP_CPP_GPU=ON -DLARP_RUST_GPU=OFF -DNEO_RELEASE=OFF
cmake --build build/nvidia
ctest --test-dir build/nvidia --output-on-failure
```

### AMD

```bat
cmake -S . -B build/amd -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLARP_CPP_GPU=ON -DLARP_RUST_GPU=OFF -DLARP_RUST_SRC=amd -DNEO_RELEASE=OFF
cmake --build build/amd
ctest --test-dir build/amd --output-on-failure
```

The historical `LARP_RUST_SRC=amd` selector also selects native AMD placement when the Rust backend is disabled. Use the corresponding FULL ZIP for runtime libraries, launch scripts and shader replacements.

## Reporting issues

[Open a Neo issue](https://github.com/larpcity/larpcity-neo/issues) with the build, GPU, driver, CPU, settings and steps to reproduce. Review logs and crash reports for private information before attaching them.

## Licence and credits

LarpCity Neo is licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)), as LarpCity is. Notices for the third-party code in this tree are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Neo is a port of LarpCity and owes everything to it and to its foundations: CNF's original `larp`, [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors, [Darner](https://github.com/tyr0nsur/Darner) and contributors, and every contributor listed in the [LarpCity credits](https://github.com/larpcity/larp#credits-contributors--license).

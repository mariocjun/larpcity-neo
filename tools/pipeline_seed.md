# Optional pipeline history reuse

## Plan a repeat launch from a local wait log

With Neo closed, use a trusted snapshot of the same installation's pipelines directory and one earlier log. The optional ranker can select up to 64 extra base keys even with a small draw history and no mask file. It requires at least one matching local base key. This mode uses only Python's standard library and the existing indexer.

~~~bat
python tools\rank_pipelines.py pipeline_index.exe "X:\snapshot\pipelines" "X:\review\ranked-pipelines.txt" --wait-log "X:\review\previous.log"
~~~

Use a fresh output file. Pass --refused-targets only when the original device's format refusals are known. Newer logs give exact identities. For older single-line records with a base key, the key and both shader names must agree with the local index. For logs without them, an ordered vertex or mesh and pixel pair can have several graphics states. The tool only considers groups of eight or fewer and skips groups whose unseen states exceed the remaining limit. The legacy plan can warm states the application never uses. The order determines which keys fit, while the runtime schedules them in catalog order.

To opt in, put the plan in the active pipelines directory as ranked-pipelines.txt and set LARP_PIPELINE_NEIGHBORS=ranked. Keep drawn retention enabled, async pipelines and quad prewarm off, and use a normal launch without preload. The runtime still enforces its commit guard. Startup time and memory use may rise. Compare the same transition on the same device and disable the mode by unsetting LARP_PIPELINE_NEIGHBORS. Keep logs and plans private.

## Import an earlier draw history

Set LARP_PIPELINE_SEED to a trusted, frozen copy of your own earlier pipelines directory. Restart with the variable unset to disable import. Do not distribute profiles. No driver binaries or shader code are imported. The current cache continues to record its own draws.

The loader reads drawn-pipelines.txt and optional quad-pipelines.txt once. It accepts at most 8192 distinct lowercase 32-digit hexadecimal keys and 278528 bytes per file. Each row ends in LF or CRLF. A malformed file contributes no keys. Only exact graphics keys can be retained. Quad hints also require a matching base and quad support. The normal residency and low commit guards apply.

By itself the switch can spend more time and memory up front to reduce first-draw waits. For an experimental shorter startup, LARP_PROFILE_WARMUP=1 also permits deferring eligible unasked graphics work. With no local history, that path requires 512 imported base keys and eight distinct matches. These thresholds are heuristics. A partial profile can cause stalls on first use. Remove both switches to return to normal scheduling. Keep the asynchronous option off when comparing.

Compare the same driver, cache state, image settings and route. Record queue-to-ready time, peak commit, wait duration, frame time percentiles and dropped draws. Reject visual regressions, new crashes or increased frame spikes. A saved-key replay cannot establish runtime gains.

## Bounded shader families on Windows

Use this experimental mode with the default synchronous pipeline settings and recorded draw history. In a command prompt in the installation folder, set the following variables for that session before starting the usual launcher.

~~~bat
set "LARP_PROFILE_WARMUP=1"
set "LARP_PIPELINE_NEIGHBORS=family"
~~~

A separate installation can use LARP_PIPELINE_SEED as described above. Keep a copy of your own earlier history outside the active cache. Leave LARP_ASYNC_PIPELINES, quad prewarm and LARP_PRELOAD unset. Explicit preload prepares the full cache. Close the command prompt and use the usual launcher with these variables unset to return to normal scheduling.

Either local or imported history must contain at least 512 keys with eight distinct matching graphics keys in the current list. Each source is checked separately. With insufficient overlap the full list runs. Matched shader combinations with at most 32 graphics states can prepare up to 4096 additional driver blobs across all combinations. Predicted entries do not request extra live pipeline residency. Compute work, known quad variants and memory guards still apply.

A first graphics miss waits for creation and can cause a visible pause. Check the pipeline warmup lines in the log for shader hits, misses, new driver pipelines and deferred work. A deferred entry can still need compilation later. Compare first-use frame spikes as well as startup duration before deciding whether to keep this mode.

## Optional mesh state prediction on Windows

In a build containing this mode, use the following settings in place of the family setting above. If the launcher clears inherited LARP variables, set these in a private copy of its PowerShell script after the reset and before it starts the executable.

~~~powershell
$env:LARP_PROFILE_WARMUP = '1'
$env:LARP_PIPELINE_NEIGHBORS = 'siblings'
~~~

This adds up to 64 speculative driver cache entries to family warmup. The pixel shader must have exactly two mesh partners. The less common pair must have exactly two distinct graphics states that also occur with the other pair. The other pair must have three to eight states. Only an additional state with recorded draw history is eligible. The shader combination itself must already exist. The prediction does not enter the live shared pipeline table or mark any new state as drawn.

Extra work during preparation can reduce a synchronous wait on first use. This cannot predict a completely new shader combination. Return to the previous behavior by changing siblings to family. Remove both settings to disable profile warmup.

For offline analysis run the developer tool with the earlier pipelines directory and the flag below. Each output row gives the predicted key, source shader pair key and donor graphics state key. Compare the first column with the new draw keys in a separate, later capture. This lists possible local predictions before runtime history and memory checks. It does not use an imported seed or create cache entries.

~~~bat
pipeline_index.exe "X:\trusted\cache\pipelines" --siblings
~~~

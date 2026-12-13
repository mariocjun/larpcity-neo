# Test fixture: the NVIDIA package's bin\launch.ps1 (neo-t2/pack.py), its own lines from the reading of
# game-dir.txt and options.ini to the last argument, unchanged but for three things:
#   - the package's folder is the parameter -Here (the script takes its own folder's parent);
#   - the title's program and its skip-the-intro argument have made-up names;
#   - where the script starts larp.exe, this one writes what it would start it with to -Out: the working
#     folder, each argument and every LARP_ variable, in the form tests/launcher/stub_main.cpp writes them.
# tests/launcher/parity.cmake runs it beside LarpNeo.exe --play (which starts that stub) and compares the two.
param([switch]$Intro, [switch]$SeriesS, [Parameter(Mandatory)][string]$Here, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
$here = $Here
$bin = Join-Path $here 'bin'

# bin\ has to be this package's: bin\package.txt (written by the packer) names the build BUILD.txt names. A bin\
# copied over from another test mixes a launcher, a program and options that do not go together.
$stamp = Join-Path $bin 'package.txt'
$buildTxt = Join-Path $here 'BUILD.txt'
if ((Test-Path -LiteralPath $stamp) -and (Test-Path -LiteralPath $buildTxt)) {
    $binBuild = ((Get-Content -LiteralPath $stamp -TotalCount 1) -replace '^\uFEFF', '').Trim()
    $ownLine = Get-Content -LiteralPath $buildTxt | Where-Object { $_ -match '^\s*Build: ' } | Select-Object -First 1
    $ownBuild = if ($ownLine) { (($ownLine -replace '^\s*Build:\s*', '').Trim() -split ' ')[0] } else { '' }
    if ($binBuild -and $ownBuild -and $binBuild -ne $ownBuild) {
        throw "bin\ is from another test (bin\package.txt: $binBuild, BUILD.txt: $ownBuild): extract the zip into an empty folder"
    }
}

$gameFile = Join-Path $here 'game-dir.txt'
if (-not (Test-Path $gameFile)) { throw 'no game-dir.txt: run configure.cmd first' }
$gameDir = (Get-Content $gameFile -TotalCount 1).Trim()
$title = Join-Path $gameDir 'title_program.exe'
if (-not (Test-Path $title)) { throw "no game at ${title}: run configure.cmd again" }

# options.ini: `key = value` lines, `;` starts a comment. A key left out keeps the value below.
$ini = Join-Path $here 'options.ini'
$opt = @{ pipeline_misses = 'wait'; graphics_mode = 'default'; preload_threads = 'high'; frame_rate = '60'; stream_budget = 'default' }
if (Test-Path $ini) {
    foreach ($line in Get-Content $ini) {
        $t = ($line -replace '[;#].*$', '').Trim()
        if (-not $t) { continue }
        $k, $v = $t -split '=', 2 | ForEach-Object { $_.Trim().ToLowerInvariant() }
        if ($null -eq $v -or -not $opt.ContainsKey($k)) {
            Write-Warning "${ini}: not an option of this package, left out: $line"
            continue
        }
        $opt[$k] = $v
    }
}
if ($opt['frame_rate'] -notin '30', '40', '60') {
    throw "${ini}: frame_rate is 30, 40 or 60, not $($opt['frame_rate'])"
}
if ($opt['stream_budget'] -notmatch '^(default|[1-9][0-9]{0,6})$') {
    throw "${ini}: stream_budget is default or a number of MB (as 2000), not $($opt['stream_budget'])"
}

# Only these switches: none taken over from the shell this is started in.
Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LARP_CACHE_DIR = Join-Path $here 'cache'
$env:LARP_DATA_DIR = Join-Path $here 'data'
$env:LARP_FRAME_RATE = $opt['frame_rate']
# preload_threads: how many threads compile pipelines. high is what the regular build's launchers ask for
# (LARP_PRELOAD_THREADS=high: 3/4 of the threads, at most 24); auto leaves it to the program, which takes
# fewer on a PC with 32 GB of memory or less.
if ($opt['preload_threads'] -notin 'high', 'auto') {
    throw "${ini}: preload_threads is high or auto, not $($opt['preload_threads'])"
}
if ($opt['preload_threads'] -eq 'high') { $env:LARP_PRELOAD_THREADS = 'high' }
Write-Host "options.ini: pipeline workers (preload_threads) $($opt['preload_threads'])"
# graphics_mode: default changes nothing. low and lowest are bundles of defaults for weak cards, which the
# program applies (LARP_GRAPHICS_MODE; README-NEO, "Low-end mode"). With a mode on, the values this file
# ships with count as not chosen, so that the mode's own take their place: frame_rate = 60 (the mode caps
# at 30 unless the menu or settings.ini names a cap), and preload_threads = high (the program's own count).
# Any other value of yours is passed on as always.
if ($opt['graphics_mode'] -notin 'default', 'low', 'lowest') {
    throw "${ini}: graphics_mode is default, low or lowest, not $($opt['graphics_mode'])"
}
if ($opt['graphics_mode'] -ne 'default') {
    $env:LARP_GRAPHICS_MODE = $opt['graphics_mode']
    if ($opt['frame_rate'] -eq '60') { Remove-Item env:LARP_FRAME_RATE }
    if ($opt['preload_threads'] -eq 'high') { Remove-Item env:LARP_PRELOAD_THREADS }
}
Write-Host "options.ini: graphics mode (graphics_mode) $($opt['graphics_mode'])"
# pipeline_misses: a graphics pipeline that is not made yet when it is first drawn in play. worker: a pipeline
# worker makes it while that draw is left out for a frame or two (LARP_ASYNC_PIPELINES=1, upstream larp #2673);
# wait: the frame waits until it is made, as before (a freeze of up to seconds).
if ($opt['pipeline_misses'] -notin 'worker', 'wait') {
    throw "${ini}: pipeline_misses is worker or wait, not $($opt['pipeline_misses'])"
}
if ($opt['pipeline_misses'] -eq 'worker') { $env:LARP_ASYNC_PIPELINES = '1' }
Write-Host "options.ini: pipelines not made at their first draw (pipeline_misses) $($opt['pipeline_misses'])"
$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
$env:LARP_DS_TRIGGERS = '1'
$env:LARP_PROMPTS = 'auto'
$env:LARP_TRAINER = '1'
# Optional: uncomment to enable MFGUnlocker (DLSS FG on RTX 30-series) or HDR10 output:
# $env:LARP_MFG_UNLOCKER = '1'
# $env:LARP_HDR = '1'
# Optional: uncomment for a minidump beside a crash file (logs\crash-....dmp, some MB; not the whole memory):
# $env:LARP_MINIDUMP = '1'

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force $env:LARP_CACHE_DIR, $env:LARP_DATA_DIR, $logs | Out-Null
$log = Join-Path $logs 'play.log'
Set-Location $here
$args_ = @('run', "`"$title`"", '--execute')
if ($SeriesS) { $args_ += @('--console', 'series-s') }
if ($opt['stream_budget'] -ne 'default') { $args_ += @('--stream-budget', $opt['stream_budget']) }
$args_ += '--'
if (-not $Intro) { $args_ += '-skipIntro' }
# In place of the start: what larp.exe would get.
$lines = @("cwd=$((Get-Location).Path)")
foreach ($a in $args_) { $lines += 'arg=' + $a.Trim('"') }
$names = [string[]](Get-ChildItem env:LARP_* | ForEach-Object { $_.Name })
[Array]::Sort($names, [StringComparer]::Ordinal)
foreach ($n in $names) { $lines += "env=$n=" + [Environment]::GetEnvironmentVariable($n) }
[IO.File]::WriteAllText($Out, ($lines -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))

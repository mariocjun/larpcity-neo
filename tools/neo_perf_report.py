#!/usr/bin/env python3
"""What a play.log says about where the frame time goes (design/PERF-RESEARCH.md, section 1).

Usage: neo_perf_report.py <play.log> [...] [--json] [--draws N] [--load cpu.csv]

Reads the GPU layer's periodic lines of one run, in the world only (5 s windows with N draws a frame or
more, 1500 unless --draws says otherwise), from a Neo or a regular build's log:
  the frame line        fps, ms a frame, "ms preparing" (the one submitting thread), "ms on the GPU" (that
                        thread standing, waiting for the card), draws a frame, the card's busy share
  times between presents  99th percentile and the change from one to the next
  device memory         optional LARP_DEVICE_MEMORY_TRACE=1 startup intervals and host memory counters
  card memory           the system's budget and the use of the card's own memory, the PC's shared memory
  Reflex                how long the title's update thread was held before a tick
  streamed memory       the pager's refusals a minute
  pipelines             sampled waits and warmup timing. JSON pipeline_wait_records contains the
                        fields observed per wait. Totals are cumulative across title threads.
                        title_creations counts only successful driver calls on the thread that
                        claimed this make. Driver timings exclude failed attempts and queue time.
                        accepted_blobs separates lookups of file-backed or in-memory data
                        from time in the successful creation callback. A file read may hit
                        the OS cache. Overlapping scopes need not be serialized by the driver.
                        Older split records without a common nth cannot be joined reliably.
  in-run A/B records    per-switch comparisons for explicit transitions in timed text logs
                        (0207, #227 and #346). Each run and switch is scored separately.
                        JSON uses ab for one comparison and ab_runs for several. The first
                        accepted in-world label is a. Simultaneous switches are excluded.
and says which of these limits the run. It is a reading of counters, not a profile: a window is called
card-limited only where a thread of ours stood waiting for the card. The frame line's "busy" share counts
every moment a host queue holds work of ours, also while that queue stands at a wait for the other one, so
a high share alone decides nothing; the verdict says so instead of guessing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Sequence

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FRAME = re.compile(
    r"([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing: copies [\d.]+ ms [\d.]+ MB; "
    r"([\d.]+) ms on the GPU; [\d.]+ ms copying back [\d.]+ MB\), (\d+) draws/frame(.*)"
)
BUSY = re.compile(r"the card about (\d+)% busy")
PRESENTS = re.compile(
    r"times between presents over (\d+) frames: shortest [\d.]+ ms, median ([\d.]+), 95th percentile [\d.]+, "
    r"99th ([\d.]+), longest ([\d.]+)(?:; change from one to the next: median [\d.]+ ms, 95th percentile ([\d.]+))?"
)
MEMORY = re.compile(
    r"card's own in use (\d+) MB of a budget of (\d+) MB, the PC's shared with the card in use (\d+) MB"
)
DEVICE_SAMPLE = re.compile(r"\bdevice memory: phase=(\w+) adapter=(\d+) interval_us=(\d+) (.*)")
DEVICE_COUNTERS = ("working_set_mib", "private_mib", "private_ws_mib", "shared_commit_mib",
                   "available_mib", "system_commit_mib", "system_limit_mib", "headroom_mib")
REFLEX = re.compile(r"Reflex: \d+ sleeps before a game tick since the last line, ([\d.]+) ms on average")
PAGER = re.compile(r"streamed memory: (\d+) refusals of [\d.]+ MB in all .*? in the last 60 s")
WAIT_HEAD = "waited for its pipeline in play"
WAIT = re.compile(r"\b(pipeline wait identity|pipeline wait driver totals|pipeline wait title creations|"
                  r"pipeline wait accepted blobs|"
                  r"waited for its pipeline in play(?: \(created in play\))?) (?=\w+=)")
WAIT_FIELD = re.compile(r'(?:^|\s)(\w+)=("[^"]*"|\[[^\]]*\]|\S+)')
WAIT_TITLE = ("wait_from_blob", "wait_compiled", "wait_blob_driver_us", "wait_compile_driver_us")
WAIT_ACCEPTED = ("wait_blob_file", "wait_blob_memory", "wait_blob_lookup_us", "wait_blob_create_us",
                 "wait_blob_other_scopes")
WAIT_COUNTS = ("created_in_play", "created_in_play_from_blob", "created_in_play_compiled")
WAIT_TIMES = ("from_blob_driver_ms", "from_blob_longest_ms", "compiled_driver_ms", "compiled_longest_ms",
              "blocked_ms_total")
BUILD = re.compile(r"larp build (\S+)")
ADAPTER = re.compile(r"selected high-performance adapter adapter=\"?(.+?)\"? vendor=")
QUEUED = re.compile(r"^(\S+?)Z? .*creations in earlier runs are queued listed=(\d+)")
MADE = re.compile(r"^(\S+?)Z? .*every queued one is made.*?loaded_with_blob=(\d+)")
WORKERS = re.compile(r"\bworkers_making_s=([\d.]+)")
CACHE_COUNTS = re.compile(r"\b(created_without_blob|shared_live|skipped_with_blob|shader_cache_hits|shader_cache_misses)=(\d+)")
STAMP = re.compile(r"T(\d+):(\d+):([\d.]+)")
AB_SWITCH = re.compile(r"\((LARP_[A-Z0-9_]+)=ab\)")
# The prose of 0207 / #227 and the key=value text of the C++ logger in #346.
AB_WORDS = re.compile(r": ([^,]+?) over the frames of the line above, ([^,]+?) from now")
AB_FIELDS = re.compile(r' previous=("[^"]+"|[^\s"]+) next=("[^"]+"|[^\s"]+)')
# The host checks every second and logs after at least five seconds.
AB_PERIOD_US = 5_000_000
AB_TICK_US = 1_000_000

# A window is card-limited where a thread of ours stood this share of the frame waiting for the card.
STOOD = 0.10
# Below this busy share the card had nothing of ours queued for a good part of the frame.
IDLE_BUSY = 75


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def seconds(stamp: str) -> float | None:
    m = STAMP.search(stamp)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None


def utc_micros(stamp: str) -> int:
    # Get-Counter emits seven fractional digits and an explicit UTC offset.
    raw = re.sub(r"(\.\d{6})\d+", r"\1", stamp)
    time = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if time.tzinfo is None:
        raise ValueError("load matching needs timestamps with a UTC offset")
    return round(time.timestamp() * 1_000_000)


def host_load(windows: list[dict], rows: list[dict]) -> dict:
    """Join one-second samples to (start, end] of the matching frame windows."""
    samples = sorted(rows, key=lambda r: utc_micros(r["utc"]))
    stamps = [utc_micros(r["utc"]) for r in samples]
    if not stamps or len(stamps) != len(set(stamps)):
        raise ValueError("expected distinct timestamps in a nonempty load CSV")
    matched = set()
    complete = 0
    for window in windows:
        if not window["frames"]:
            continue
        end = utc_micros(window["utc"])
        start = end - round(window["frames"] * window["ms"] * 1000)
        lo, hi = bisect_right(stamps, start), bisect_right(stamps, end)
        times = [start, *stamps[lo:hi], end]
        # Allow the original sampler 0.8 seconds of scheduling jitter. Use
        # integer microseconds so a gap of exactly 1.8 seconds is accepted.
        if lo == hi or any(b - a > 1_800_000 for a, b in zip(times, times[1:])):
            continue
        selected = samples[lo:hi]
        if any(int(s["neo_instances"]) != 1 for s in selected):
            continue
        if len({s["neo_pid"] for s in selected if s.get("neo_pid")}) > 1:
            continue
        complete += 1
        # The reported frame durations are rounded. Avoid counting a sample
        # twice when the reconstructed intervals overlap slightly.
        matched.update(range(lo, hi))

    def number(value: str) -> float:
        v = float(value)
        if not math.isfinite(v) or v < 0:
            raise ValueError("load counters must be finite and nonnegative")
        return v

    valid = [samples[i] for i in sorted(matched)]
    available = [number(r["available_mb"]) for r in valid]
    commit = [max(0, number(r["commit_limit_bytes"]) - number(r["committed_bytes"])) / 2**20
              for r in valid if r.get("committed_bytes") and r.get("commit_limit_bytes")
              and number(r["commit_limit_bytes"]) > 0]

    def peak(name: str, scale: int = 1) -> float | None:
        return max((number(r[name]) / scale for r in valid if r.get(name)), default=None)

    return {
        "covered_windows": complete, "excluded_windows": len(windows) - complete, "samples": len(valid),
        "available_min_mib": min(available, default=None), "below_512_mib": sum(v < 512 for v in available),
        "commit_samples": len(commit), "commit_headroom_min_mib": min(commit, default=None),
        "neo_working_set_peak_mib": peak("neo_working_set_bytes", 2**20),
        "neo_private_peak_mib": peak("neo_private_bytes", 2**20),
        "pages_input_peak_per_sec": peak("pages_input_per_sec"),
        "build_peak_pct": peak("build_pct"), "other_peak_pct": peak("outside_neo_pct"),
    }


def ab_time(line: str) -> int | None:
    try:
        return utc_micros(line.split(maxsplit=1)[0])
    except (ValueError, OverflowError, OSError, IndexError):
        return None


def ab_transition(tail: str) -> tuple[str, str] | None:
    """The first label is for the preceding headline. The second predicts the next window."""
    match = AB_WORDS.fullmatch(tail) or AB_FIELDS.fullmatch(tail)
    if not match:
        return None
    previous, following = (v.strip('"').strip() for v in match.groups())
    if not previous or not following or previous == following:
        return None
    return previous, following


def adjacent(x: dict, y: dict) -> bool:
    # One report per five seconds or longer. A missing headline, extra presents line or
    # untagged/menu window breaks the sequence. The next duration can expose whole lost
    # reports. Allow a meter tick for logging jitter and half a printed 0.1 ms per frame.
    if y["sequence"] != x["sequence"] + 1 or x["transition"] != y["transition"][::-1]:
        return False
    gap = y["end"] - x["end"]
    duration = y["frames"] * y["ms"] * 1000
    return gap >= AB_PERIOD_US - AB_TICK_US and abs(gap - duration) <= AB_TICK_US + y["frames"] * 50


def ab_summary(run: int, switch: str, windows: list[dict]) -> dict:
    """Describe overlapping pairs. Route, load and concurrent work can still vary."""
    a, b = windows[0]["transition"]
    phases = {}
    for label in (a, b):
        group = [w for w in windows if w["transition"][0] == label]
        steps = [w["step95"] for w in group if w["step95"] is not None]
        phases[label] = {
            "windows": len(group),
            "fps_median": median(w["fps"] for w in group),
            "fps_p10": percentile([w["fps"] for w in group], 0.1),
            "frame_ms_median": median(w["ms"] for w in group),
            "draws_median": median(w["draws"] for w in group),
            "present_step_p95_ms_median": median(steps) if steps else None,
        }
    a_first: list[float] = []
    b_first: list[float] = []
    draw_diffs: list[int] = []
    for x, y in zip(windows, windows[1:]):
        if not adjacent(x, y):
            continue
        first, second = (x, y) if x["transition"][0] == a else (y, x)
        (a_first if first is x else b_first).append(second["ms"] - first["ms"])
        draw_diffs.append(second["draws"] - first["draws"])
    ms_diffs = a_first + b_first
    orders = [median(d) for d in (a_first, b_first) if d]
    return {
        "run": run,
        "switch": switch,
        "a": a,
        "b": b,
        "phases": phases,
        "pairs": len(ms_diffs),
        "pairs_a_first": len(a_first),
        "pairs_b_first": len(b_first),
        "pair_ms_diff": sum(orders) / len(orders) if orders else None,
        "pair_ms_diff_a_first_median": median(a_first) if a_first else None,
        "pair_ms_diff_b_first_median": median(b_first) if b_first else None,
        "pair_ms_diff_p25": percentile(ms_diffs, 0.25),
        "pair_ms_diff_p75": percentile(ms_diffs, 0.75),
        "pair_draws_diff_median": median(draw_diffs) if draw_diffs else None,
        "pairs_b_faster_pct": round(100 * sum(1 for d in ms_diffs if d < 0) / len(ms_diffs)) if ms_diffs else None,
    }


def ab_reports(windows: list[dict], draws: int, orphans: int) -> dict:
    # Never overwrite a switch with a second marker, even when they use identical labels.
    groups: dict[tuple[int, str], list[dict]] = {}
    notes = []
    if orphans:
        notes.append(f"{orphans} phase records lacked a matching timed frame window")
    ambiguous = 0
    for w in windows:
        tags = w["tags"]
        if not tags or w["draws"] < draws:
            continue
        switch, transition = next(iter(tags.items()))
        if len(tags) != 1 or transition is None:
            ambiguous += 1
            continue
        groups.setdefault((w["run"], switch), []).append(dict(w, transition=transition))
    if ambiguous:
        notes.append(f"{ambiguous} in-world windows had simultaneous, duplicate or invalid transitions")
    reports = []
    for (run, switch), group in groups.items():
        labels = {w["transition"][0] for w in group}
        if len(labels) != 2 or any(set(w["transition"]) != labels for w in group):
            notes.append(f"run {run} {switch} lacked two consistent observed phases")
            continue
        reports.append(ab_summary(run, switch, group))
    # Preserve the single-switch response when only one comparison is usable.
    result: dict = {"ab": reports[0] if len(reports) == 1 else None}
    if len(reports) > 1:
        result["ab_runs"] = reports
    if notes:
        result["ab_notes"] = notes
    return result


def wait_fields(tail: str) -> dict:
    fields = {}
    for key, value in WAIT_FIELD.findall(tail):
        value = value.strip('"')
        if key in ("ms", "nth", "frame", *WAIT_COUNTS, *WAIT_TITLE, *WAIT_ACCEPTED) and re.fullmatch(r"[0-9]{1,20}", value):
            fields[key] = int(value)
        elif key in WAIT_TIMES and re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]+)?", value):
            fields[key] = float(value)
        elif key in ("made_by_this_thread", "compute", "lasting", "quad") and value in ("true", "false"):
            fields[key] = value == "true"
        elif key in ("pso", "base_pso") and re.fullmatch(r"[0-9a-fA-F]{32}", value):
            fields[key] = value.lower()
        elif key == "shaders" and re.fullmatch(r"\[[a-z_]+ [0-9a-fA-F]{1,16}(?:, [a-z_]+ [0-9a-fA-F]{1,16})*\]", value):
            fields[key] = value
    return fields


def pipeline_waits(records: list[tuple[int, str, dict]]) -> list[dict]:
    # The old single-line format is self-contained. Early split C++ logs
    # have unnumbered records, sometimes two headlines before either detail.
    # Neither proximity nor the order of nth establishes a match.
    groups: dict[tuple[int, int], dict] = {}
    events = []
    for run, kind, fields in records:
        if kind == WAIT_HEAD and "ms" in fields:
            events.append({"run": run, **fields})
        if fields.get("nth"):
            group = groups.setdefault((run, fields["nth"]), {})
            group[kind] = fields if kind not in group else None

    for event in events:
        group = groups.get((event["run"], event.get("nth")), {})
        if group.get(WAIT_HEAD):
            for kind, fields in group.items():
                if kind != WAIT_HEAD and fields and all(event.get(k, v) == v for k, v in fields.items()):
                    event.update(fields)
        # A blob hit in these totals may belong to any earlier title-thread
        # creation. The worker another thread waited for is outside them.
        totals = {k: event.pop(k) for k in (*WAIT_COUNTS, *WAIT_TIMES) if k in event}
        if totals:
            event["totals"] = totals
        title = {k: event.pop(k) for k in WAIT_TITLE if k in event}
        blobs = {k: event.pop(k) for k in WAIT_ACCEPTED if k in event}
        if event.get("made_by_this_thread"):
            if title:
                event["title_creations"] = title
            # A dropped line cannot supply a zero. Accept a complete sample
            # if it agrees with any per-thread count and duration we have.
            if len(blobs) == len(WAIT_ACCEPTED):
                loaded = blobs["wait_blob_file"] + blobs["wait_blob_memory"]
                created = blobs["wait_blob_create_us"]
                if (loaded and loaded == title.get("wait_from_blob", loaded)
                        and created <= title.get("wait_blob_driver_us", created)):
                    event["accepted_blobs"] = blobs
    return events


def analyze(log_text: str, draws: int = 1500, load: list[dict] | None = None) -> dict:
    """A JSON-serializable summary of one log's in-world windows, with its findings."""
    windows: list[dict] = []
    device: list[dict] = []
    pending = None  # the presents line comes before the frame line it belongs to
    refusals: list[int] = []
    wait_parts: list[tuple[int, str, dict]] = []
    wait_run = 1
    build = adapter = None
    queued_at = start = counts = None
    heap_line = perf_lines = 0
    has_ab = "=ab)" in log_text
    run = 1
    sequence = orphans = 0
    target = last_end = None
    for raw in log_text.splitlines():
        line = ANSI.sub("", raw)
        # The runner and GPU can both announce the build during a single startup.
        if (has_ab or wait_parts or counts is not None or queued_at is not None) and (
                BUILD.search(line) or ADAPTER.search(line) or QUEUED.search(line)):
            if wait_parts and wait_parts[-1][0] == wait_run:
                wait_run += 1
            counts = queued_at = None
            if windows and windows[-1]["run"] == run:
                run += 1
            target = pending = last_end = None
        if "times between presents over " in line:
            sequence += 1
            pending = target = None
        if has_ab and (marker := AB_SWITCH.search(line)):
            stamp = ab_time(line)
            if target is None or stamp is None or not (0 <= stamp - target["end"] < AB_PERIOD_US):
                orphans += 1
                pending = None
            else:
                switch = marker.group(1)
                tags = target["tags"]
                transition = ab_transition(line[marker.end():].rstrip())
                if switch in {"LARP_OPT_RECORD_PRIORITY", "LARP_NEO_RECORD_PRIORITY"} and transition:
                    if set(transition) != {"raised", "as the title made them"}:
                        transition = None
                if AB_SWITCH.search(line, marker.end()):
                    transition = None
                tags[switch] = None if switch in tags else transition
            continue
        if build is None and (m := BUILD.search(line)):
            build = m.group(1)
        if adapter is None and (m := ADAPTER.search(line)):
            adapter = m.group(1)
        if line.startswith("nvidia") and "shader heap" in line:
            heap_line += 1
        if "larp::perf" in line:
            perf_lines += 1
        if m := DEVICE_SAMPLE.search(line):
            phase, ordinal, elapsed, tail = m.groups()
            values = dict(re.findall(r"\b(\w+_mib)=(-?\d+)\b", tail))
            row = {"phase": phase, "adapter": int(ordinal), "interval_us": int(elapsed)}
            for key in DEVICE_COUNTERS:
                value = int(values.get(key, "-1"))
                row[key] = value if value >= 0 else None
            device.append(row)
            continue
        if m := PRESENTS.search(line):
            pending = (float(m.group(3)), float(m.group(5)) if m.group(5) else None, int(m.group(1)),
                       ab_time(line) if has_ab else None)
            continue
        if m := FRAME.search(line):
            if pending is None:
                sequence += 1
            end = ab_time(line) if has_ab else None
            if end is not None and last_end is not None and end < last_end:
                run += 1
            last_end = end
            busy = BUSY.search(m.group(6))
            windows.append(
                {
                    "run": run,
                    "sequence": sequence,
                    "end": end,
                    "tags": {},
                    "utc": line.split(maxsplit=1)[0],
                    "frames": pending[2] if pending else None,
                    "fps": float(m.group(1)),
                    "ms": float(m.group(2)),
                    "preparing": float(m.group(3)),
                    "stood": float(m.group(4)),
                    "draws": int(m.group(5)),
                    "busy": int(busy.group(1)) if busy else None,
                    "p99": pending[0] if pending else None,
                    "step95": pending[1] if pending else None,
                    "hold": None,
                    "use": None,
                    "budget": None,
                    "shared": None,
                }
            )
            frame = windows[-1]
            target = None
            if (has_ab and pending and pending[2] >= 2 and pending[3] is not None and end is not None
                    and 0 <= end - pending[3] < AB_PERIOD_US
                    and all(math.isfinite(frame[k]) and frame[k] > 0 for k in ("ms", "fps"))):
                target = frame
            pending = None
            continue
        if " fps, " in line and "ms/frame" in line:
            # A damaged headline must not pass its presents or phase on to another window.
            if pending is None:
                sequence += 1
            pending = target = None
            continue
        if m := QUEUED.search(line):
            queued_at = seconds(m.group(1))
            counts = None
            continue
        # Test 9 splits counts and timings across two records. Older logs use one.
        if start is None and "every queued one is made" in line:
            if m := MADE.search(line):
                at = seconds(m.group(1))
                counts = {
                    "seconds": round(at - queued_at, 1) if at is not None and queued_at is not None else None,
                    "loaded_with_blob": int(m.group(2)),
                }
            if counts is not None:
                counts.update({name: int(value) for name, value in CACHE_COUNTS.findall(line)})
                if m := WORKERS.search(line):
                    blobs = counts["loaded_with_blob"]
                    compiled = counts.get("created_without_blob")
                    # Old complete one-line reports can account for all work.
                    # A missing count in a split or damaged report is unknown.
                    made = re.search(r"\bmade=(\d+)", line)
                    if compiled is None and made and MADE.search(line) and "skipped_with_blob" in counts:
                        compiled = int(made.group(1)) - blobs - counts["skipped_with_blob"]
                    counts["worker_ms_per_blob"] = (
                        round(1000 * float(m.group(1)) / blobs, 1) if blobs and compiled == 0 else None
                    )
                    start = counts
            continue
        if m := PAGER.search(line):
            refusals.append(int(m.group(1)))
            continue
        if m := WAIT.search(line):
            wait_parts.append((wait_run, m.group(1), wait_fields(line[m.end():])))
            continue
        if not windows:
            continue
        if m := MEMORY.search(line):
            windows[-1].update(use=int(m.group(1)), budget=int(m.group(2)), shared=int(m.group(3)))
        elif m := REFLEX.search(line):
            windows[-1]["hold"] = float(m.group(1))

    wait_records = pipeline_waits(wait_parts)
    waits = [event["ms"] for event in wait_records]
    world = [w for w in windows if w["draws"] >= draws]

    def column(key: str) -> list[float]:
        return [w[key] for w in world if w[key] is not None]

    def limited(w: dict) -> bool:
        return w["stood"] >= STOOD * w["ms"] or (w["hold"] or 0.0) >= STOOD * w["ms"]

    def share(count: int) -> int:
        return round(100 * count / len(world)) if world else 0

    with_memory = [w for w in world if w["budget"]]
    over = [w for w in with_memory if w["use"] >= w["budget"]]
    result = {
        "build": build,
        "adapter": adapter,
        "windows": len(windows),
        "in_world": len(world),
        "fps_median": percentile(column("fps"), 0.5),
        "fps_p10": percentile(column("fps"), 0.1),
        "frame_ms_median": percentile(column("ms"), 0.5),
        "draws_median": percentile(column("draws"), 0.5),
        "preparing_ms_median": percentile(column("preparing"), 0.5),
        "preparing_share_pct": percentile([100 * w["preparing"] / w["ms"] for w in world if w["ms"]], 0.5),
        "stood_ms_median": percentile(column("stood"), 0.5),
        "reflex_hold_ms_median": percentile(column("hold"), 0.5),
        "busy_pct_median": percentile(column("busy"), 0.5),
        "card_limited_pct": share(sum(1 for w in world if limited(w))),
        "present_p99_ms_median": percentile(column("p99"), 0.5),
        "present_step_p95_ms_median": percentile(column("step95"), 0.5),
        "budget_low_mb": min((w["budget"] for w in with_memory), default=None),
        "use_high_mb": max((w["use"] for w in with_memory), default=None),
        "shared_high_mb": max((w["shared"] for w in with_memory), default=None),
        "over_budget_pct": round(100 * len(over) / len(with_memory)) if with_memory else None,
        "pager_refusals_a_minute_median": percentile(refusals, 0.5),
        "pager_refusals_a_minute_most": max(refusals, default=None),
        "pipeline_waits_in_play": len(waits),
        "pipeline_wait_longest_ms": max(waits, default=None),
        "start": start,
        "shader_heap_line": bool(heap_line),
        "perf_lines": perf_lines,
        **ab_reports(windows, draws, orphans),
        "findings": [],
    }

    if device:
        result["device_memory"] = device
    if load is not None:
        result["host_load"] = host_load(world, load)

    def finding(code: str, message: str) -> None:
        result["findings"].append({"code": code, "message": message})

    if waits:
        result["pipeline_wait_records"] = wait_records
        finding(
            "PIPELINE_WAITS",
            f"Logged {len(waits)} sampled pipeline waits in play. Longest logged wait {max(waits)} ms.",
        )
    if not world:
        finding("NO_WORLD_WINDOWS", "No 5 s window in the world: nothing to say about frame time.")
        return result
    busy = result["busy_pct_median"]
    if result["card_limited_pct"] >= 50:
        finding(
            "CARD_LIMITED",
            f"In {result['card_limited_pct']}% of the windows a thread stood {round(STOOD * 100)}% of the frame "
            "or more waiting for the card (the submitting thread, or the update thread held by Reflex).",
        )
    elif busy is not None and busy < IDLE_BUSY:
        finding(
            "CPU_CHAIN_LIMITED",
            f"The card had nothing of ours queued {100 - round(busy)}% of the frame and nothing stood waiting "
            "for it: the limit is the title's threads and the submitting thread "
            f"(preparing is {round(result['preparing_share_pct'])}% of the frame). LARP_PERF_LOG=1 names the thread.",
        )
    else:
        finding(
            "UNDECIDED",
            "Nothing of ours stood waiting for the card in most windows, yet a host queue held work most of "
            "the frame"
            + (f" ({round(busy)}%)" if busy is not None else " (no card clock in this log)")
            + ": the counters cannot tell card work from queues waiting for each other. "
            "LARP_CARD_TIMES=1 with LARP_LOG=info,larp_gpu::host=debug says which.",
        )
    if result["over_budget_pct"] is not None and result["over_budget_pct"] >= 10:
        finding(
            "OVER_CARD_BUDGET",
            f"The card's own memory was at or over the system's budget in {result['over_budget_pct']}% of the "
            f"windows (use up to {result['use_high_mb']} MB, budget down to {result['budget_low_mb']} MB): "
            "the system moves the excess to the PC's memory.",
        )
    if refusals and result["pager_refusals_a_minute_median"] >= 1_000_000:
        finding(
            "PAGER_SPIN",
            f"The pager refused {result['pager_refusals_a_minute_median'] / 1e6:.1f} million requests a minute "
            f"(median; most {result['pager_refusals_a_minute_most'] / 1e6:.1f} million): a title thread retries "
            "at once on a lock.",
        )
    if start and start["worker_ms_per_blob"] is not None and start["loaded_with_blob"] >= 1000 \
            and start["worker_ms_per_blob"] >= 100:
        finding(
            "SLOW_PIPELINE_LOADS",
            f"The start made {start['loaded_with_blob']} pipelines from their blobs at "
            f"{start['worker_ms_per_blob']} ms of worker time each (30 to 50 is usual): the driver's own cache "
            "or shader heap, or the drive.",
        )
    return result


def render_text(report: dict) -> str:
    def n(value, unit: str = "") -> str:
        return "-" if value is None else f"{value:g}{unit}"

    lines = [
        f"build {report['build'] or '?'}, card {report['adapter'] or '?'}: "
        f"{report['in_world']} of {report['windows']} windows in the world"
    ]
    if report["in_world"]:
        lines += [
            f"  fps median {n(report['fps_median'])}, 10th percentile {n(report['fps_p10'])}; "
            f"{n(report['frame_ms_median'], ' ms')} a frame at {n(report['draws_median'])} draws",
            f"  preparing {n(report['preparing_ms_median'], ' ms')} ({n(round(report['preparing_share_pct']), '%')} "
            f"of the frame); the submitting thread stood {n(report['stood_ms_median'], ' ms')} waiting for the "
            f"card; Reflex held the update thread {n(report['reflex_hold_ms_median'], ' ms')}; "
            f"card busy {n(report['busy_pct_median'], '%')}",
            f"  between presents: 99th percentile {n(report['present_p99_ms_median'], ' ms')}, change to the "
            f"next 95th percentile {n(report['present_step_p95_ms_median'], ' ms')}",
            f"  card memory: budget down to {n(report['budget_low_mb'], ' MB')}, use up to "
            f"{n(report['use_high_mb'], ' MB')}, over in {n(report['over_budget_pct'], '%')} of the windows; "
            f"shared up to {n(report['shared_high_mb'], ' MB')}",
        ]
    if report.get("pipeline_wait_records"):
        longest = max(report["pipeline_wait_records"], key=lambda row: row["ms"])
        details = " ".join(f"{key}={longest[key]}" for key in
                           ("run", "nth", "frame", "pso", "quad", "base_pso", "made_by_this_thread", "shaders")
                           if key in longest)
        lines.append(f"  longest logged pipeline wait {longest['ms']} ms, {details}")
        if title := longest.get("title_creations"):
            lines.append("  successful driver calls by this waiter " + " ".join(f"{k}={v}" for k, v in title.items()))
        if blobs := longest.get("accepted_blobs"):
            lines.append(
                f"  accepted cached pipelines, file {blobs['wait_blob_file']}, memory {blobs['wait_blob_memory']}, "
                f"lookup {blobs['wait_blob_lookup_us']} us, creation callback {blobs['wait_blob_create_us']} us, "
                f"other overlapping calls {blobs['wait_blob_other_scopes']}"
            )
        if totals := longest.get("totals"):
            lines.append("  cumulative title-thread totals across waits, including earlier work "
                         + " ".join(f"{k}={v}" for k, v in totals.items()))
    if report.get("device_memory"):
        lines.append("  device startup intervals, including setup and logging (MiB, - means unavailable)")
        for phase in report["device_memory"]:
            lines.append(
                f"    {phase['phase']} adapter {phase['adapter']} after {phase['interval_us'] / 1000:.3f} ms"
                f"   available {n(phase['available_mib'])}   commit headroom {n(phase['headroom_mib'])}"
                f"   working set {n(phase['working_set_mib'])}   private bytes {n(phase['private_mib'])}"
                f"   private working set {n(phase['private_ws_mib'])}   shared commit {n(phase['shared_commit_mib'])}"
            )
    if load := report.get("host_load"):
        lines += [
            f"  host load: {load['samples']} samples in {load['covered_windows']} windows, "
            f"{load['excluded_windows']} excluded, compiler peak {n(load['build_peak_pct'], '%')}",
            f"  minimum available RAM {n(load['available_min_mib'], ' MiB')}, "
            f"minimum commit headroom {n(load['commit_headroom_min_mib'], ' MiB')} "
            f"({load['commit_samples']} commit samples)",
            f"  Neo peaks: working set {n(load['neo_working_set_peak_mib'], ' MiB')}, "
            f"private bytes {n(load['neo_private_peak_mib'], ' MiB')}",
        ]
    start = report["start"]
    if start:
        summary = f"  start: {n(start['seconds'], ' s')} for the queued pipelines, {start['loaded_with_blob']} from blobs"
        if "created_without_blob" in start:
            summary += f", {start['created_without_blob']} created without a blob"
        if start["worker_ms_per_blob"] is not None:
            summary += f", {n(start['worker_ms_per_blob'], ' ms')} of worker time per blob"
        lines.append(summary)
        if "shader_cache_hits" in start:
            misses = start.get("shader_cache_misses", "unreported")
            lines.append(f"  shader cache: {start['shader_cache_hits']} hits, {misses} misses")
    for note in report.get("ab_notes", []):
        lines.append(f"  Excluded from A/B because {note}.")
    for ab in report.get("ab_runs", []) or ([report["ab"]] if report.get("ab") else []):
        lines.append(f"  A/B of {ab['switch']} in run {ab['run']} (a = {ab['a']}, b = {ab['b']})")
        for key in ("a", "b"):
            p = ab["phases"][ab[key]]
            lines.append(
                f"    {key} had {p['windows']} in-world windows, median {p['fps_median']:.1f} fps, "
                f"10th percentile {p['fps_p10']:.1f} fps, {p['frame_ms_median']:.1f} ms a frame "
                f"at {p['draws_median']:g} draws, median 95th percentile change between presents "
                f"{n(p['present_step_p95_ms_median'], ' ms')}"
            )
        if not ab["pairs"]:
            lines.append("    No valid adjacent pair of in-world windows.")
            continue

        def signed(value) -> str:
            return "-" if value is None else f"{value:+.1f}"

        lines.append(
            f"    {ab['pairs']} adjacent pairs, b minus a {signed(ab['pair_ms_diff'])} ms a frame "
            f"(a first {signed(ab['pair_ms_diff_a_first_median'])} from {ab['pairs_a_first']}, "
            f"b first {signed(ab['pair_ms_diff_b_first_median'])} from {ab['pairs_b_first']}). "
            f"Middle half {signed(ab['pair_ms_diff_p25'])} to {signed(ab['pair_ms_diff_p75'])} ms, "
            f"median draw difference {ab['pair_draws_diff_median']:+g}, b faster in {ab['pairs_b_faster_pct']}%."
        )
        if not ab["pairs_a_first"] or not ab["pairs_b_first"]:
            lines.append("    Only one order was observed. The difference is that order's median.")
        else:
            lines.append("    The difference averages the two order medians.")
        lines.append("    Pairs can share windows. Scene changes and other work can affect the differences.")
    for finding in report["findings"]:
        lines.append(f"  [{finding['code']}] {finding['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="one JSON list instead of text")
    parser.add_argument("--draws", type=int, default=1500, help="draws a frame from which a window is in the world")
    parser.add_argument("--load", type=Path, help="one matching measure-neo-load.ps1 CSV, for a single log")
    args = parser.parse_args(argv)
    load = None
    if args.load:
        if len(args.logs) != 1:
            parser.error("--load needs exactly one play log")
        try:
            with args.load.open(encoding="utf-8-sig", newline="") as source:
                load = list(csv.DictReader(source))
        except (OSError, csv.Error, ValueError) as exc:
            parser.error(str(exc))
    reports = []
    for path in args.logs:
        try:
            report = analyze(path.read_text(encoding="utf-8", errors="replace"), args.draws, load)
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            parser.error(f"cannot read the log or load samples ({exc})")
        report["log"] = path.name
        reports.append(report)
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        print("\n".join(f"{r['log']}\n{render_text(r)}" for r in reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())

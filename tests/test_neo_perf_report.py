import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "neo_perf_report.py"

# The tool is a script in tools/, not a package: loaded by its path, so that the test runs from any folder
# (unittest, pytest) and no import here depends on a search path a checker does not know.
_spec = importlib.util.spec_from_file_location("neo_perf_report", TOOL)
assert _spec is not None and _spec.loader is not None
_tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _tool
_spec.loader.exec_module(_tool)
analyze = _tool.analyze
render_text = _tool.render_text


def window(fps, ms, preparing, stood, draws, busy=None, hold=None, use=None, budget=None, p99=40.0, step=8.0):
    """The lines of one 5 s window, in the order the layer writes them."""
    tail = f"; the card about {busy}% busy" if busy is not None else ""
    lines = [
        f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host: times between presents over 136 frames: shortest 26.1 ms, "
        f"median 36.5, 95th percentile 48.0, 99th {p99}, longest 52.3; change from one to the next: median 3.4 ms, "
        f"95th percentile {step}, largest 21.7",
        f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host: {fps} fps, {ms} ms/frame ({preparing} ms preparing: copies "
        f"0.1 ms 0.2 MB; {stood} ms on the GPU; 0.1 ms copying back 0.0 MB), {draws} draws/frame; dropped per "
        f"frame: 0 without a host pipeline (0 being made), 0 indirect executions{tail}",
    ]
    if budget is not None:
        lines.append(
            f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host:   card memory, the system's count: the card's own in use "
            f"{use} MB of a budget of {budget} MB, the PC's shared with the card in use 900 MB of 15588 MB"
        )
    if hold is not None:
        lines.append(
            f"2026-12-09T03:39:35.0Z  INFO larp_gpu::reflex:   Reflex: 95 sleeps before a game tick since the last "
            f"line, {hold} ms on average, the longest 44.0 ms"
        )
    return "\n".join(lines) + "\n"


def codes(report):
    return [f["code"] for f in report["findings"]]


def phase(was_raised, *, cpp=False, switch=None):
    """The text records emitted after a headline by 0207 / #227 and by #346."""
    was, now = ("raised", "as the title made them") if was_raised else ("as the title made them", "raised")
    if cpp:
        name = switch or "LARP_NEO_RECORD_PRIORITY"

        def field(label):
            return f'"{label}"' if " " in label else label

        return (f"2026-12-09T03:39:34.9Z  INFO gpu: recording threads ({name}=ab) "
                f"previous={field(was)} next={field(now)}\n")
    name = switch or "LARP_OPT_RECORD_PRIORITY"
    return (
        f"2026-12-09T03:39:34.9Z  INFO larp_gpu::list: recording threads ({name}=ab): {was} over "
        f"the frames of the line above, {now} from now\n"
    )


def ab_window(index, ms, *markers, draws=6000):
    # A realistic report clock that crosses midnight. The shared window fixture repeats its timestamp.
    end = datetime(2026, 12, 9, 23, 59, 50, tzinfo=timezone.utc) + timedelta(seconds=index * 5)
    stamp = end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    block = window(round(1000 / ms, 1), ms, 4.0, 0.0, draws, busy=80, use=1000, budget=7000)
    block = block.replace("136 frames", f"{math.ceil(5000 / ms)} frames") + "".join(markers)
    return block.replace("2026-12-09T03:39:34.9Z", stamp)


class NeoPerfReportTests(unittest.TestCase):
    def test_device_sample_ordinal_does_not_override_adapter_name(self):
        selected = 'INFO host: selected high-performance adapter adapter="Arc B580" vendor=0x8086\n'
        sample = "INFO host: device memory: phase=create adapter=1 interval_us=843 working_set_mib=41\n"
        for trace in (selected + sample, sample + selected, sample + selected + sample):
            with self.subTest(trace=trace):
                report = analyze(trace)
                self.assertEqual(report["adapter"], "Arc B580")
                self.assertEqual(report["device_memory"][0]["adapter"], 1)
                self.assertIn("card Arc B580", render_text(report))
        self.assertIsNone(analyze(sample)["adapter"])

    def test_device_startup_counters_are_separate_from_frame_and_card_memory(self):
        trace = (
            "INFO host: device memory: phase=begin adapter=0 interval_us=0 working_set_mib=-1 private_mib=-1 "
            "private_ws_mib=-1 shared_commit_mib=-1 available_mib=-1 system_commit_mib=-1 "
            "system_limit_mib=-1 headroom_mib=-1\n"
            "INFO host: device memory: phase=create adapter=1 interval_us=234567 working_set_mib=23 private_mib=19 "
            "private_ws_mib=8 shared_commit_mib=0 available_mib=258 system_commit_mib=600 system_limit_mib=700 "
            "headroom_mib=99\n"
            "INFO host: device memory: phase=default_create adapter=0 interval_us=1000 working_set_mib=14\n"
        )
        data = analyze(trace)
        self.assertEqual(data["windows"], 0)
        self.assertIsNone(data["use_high_mb"])
        first, second, tail = data["device_memory"]
        self.assertIsNone(first["working_set_mib"])
        self.assertEqual((second["shared_commit_mib"], second["headroom_mib"]), (0, 99))
        self.assertEqual((tail["phase"], tail["working_set_mib"]), ("default_create", 14))
        self.assertIsNone(tail["available_mib"])
        self.assertIn("create adapter 1 after 234.567 ms   available 258   commit headroom 99", render_text(data))
        self.assertNotIn("device_memory", analyze("No tracing"))

    def test_host_samples_match_the_interval_and_keep_memory_categories_separate(self):
        # 136 * 25 ms is 3.4 s ending at 34.9. Ignore the sample at 31.5
        # and one after the end. The second row has the original CSV layout.
        samples = [dict(utc=f"2026-12-09T03:39:{time}000000Z", available_mb=str(available),
                        neo_instances="1", build_pct=build, outside_neo_pct="13")
                   for time, available, build in [("31.5", 1, "90"), ("32.0", 640, "0"),
                                                  ("33.0", 258, "1.5"), ("34.9", 400, "0"), ("35.0", 0, "99")]]
        samples[2]["utc"] = "2026-12-09T09:09:33.1000000+05:30"
        samples[1].update(committed_bytes=str(41 << 30), commit_limit_bytes=str(48 << 30),
                          neo_private_bytes=str(18 << 30), neo_working_set_bytes=str(24 << 30))
        samples[3].update(committed_bytes=str(45 << 30), commit_limit_bytes=str(48 << 30))
        frame = window(40, 25, 2, 4, 5500)
        data = analyze(frame * 2, load=list(reversed(samples)))
        load = data["host_load"]
        self.assertEqual((load["covered_windows"], load["samples"], load["commit_samples"]), (2, 3, 2))
        self.assertEqual((load["available_min_mib"], load["below_512_mib"]), (258, 2))
        self.assertEqual((load["build_peak_pct"], load["commit_headroom_min_mib"]), (1.5, 3072))
        self.assertEqual((load["neo_private_peak_mib"], load["neo_working_set_peak_mib"]), (18432, 24576))
        self.assertIn("minimum commit headroom 3072 MiB", render_text(data))

    def test_legacy_csv_missing_process_multiple_instances_and_sampling_gaps(self):
        frame = window(40, 25, 2, 4, 5500)
        rows = [dict(utc=f"2026-12-09T03:39:{s}Z", available_mb="280", neo_instances="1", build_pct="0")
                for s in (32, 33, 34)]
        legacy = analyze(frame, load=rows)["host_load"]
        self.assertIsNone(legacy["commit_headroom_min_mib"])
        self.assertEqual((legacy["available_min_mib"], legacy["build_peak_pct"]), (280, 0))
        for selected in [rows[::2], [rows[0], dict(rows[1], neo_instances="2"), rows[2]],
                         [dict(row, neo_pid=str(i)) for i, row in enumerate(rows)]]:
            load = analyze(frame, load=selected)["host_load"]
            self.assertEqual((load["covered_windows"], load["excluded_windows"]), (0, 1))
            self.assertIsNone(load["build_peak_pct"])
            self.assertIsNone(load["available_min_mib"])
        self.assertEqual(analyze(frame, draws=6000, load=rows)["host_load"]["samples"], 0)
        self.assertNotIn("host_load", analyze(frame))
        for bad in [[], rows * 2, [dict(rows[0], utc="2026-12-09T03:39:31")],
                    [dict(rows[0], available_mb="nan"), *rows[1:]]]:
            with self.assertRaises(ValueError):
                analyze(frame, load=bad)

    def test_menu_windows_are_left_out(self):
        report = analyze(window(60.0, 16.6, 0.1, 0.0, 12) * 5)
        self.assertEqual(report["windows"], 5)
        self.assertEqual(report["in_world"], 0)
        self.assertEqual(codes(report), ["NO_WORLD_WINDOWS"])

    def test_a_thread_standing_for_the_card_is_card_limited(self):
        log = "larp build neo-t2 (d14fdd0)\n" + window(20.0, 50.0, 8.0, 9.0, 6000, busy=99) * 6
        report = analyze(log)
        self.assertEqual(report["build"], "neo-t2")
        self.assertEqual(report["card_limited_pct"], 100)
        self.assertEqual(codes(report), ["CARD_LIMITED"])

    def test_reflex_holding_the_update_thread_is_card_limited(self):
        report = analyze(window(19.0, 52.0, 8.0, 0.5, 6000, busy=98, hold=30.0) * 4)
        self.assertIn("CARD_LIMITED", codes(report))

    def test_an_idle_card_with_nothing_standing_is_the_cpu_chain(self):
        report = analyze(window(29.1, 34.4, 8.3, 0.0, 8700, busy=60, hold=0.0) * 4)
        self.assertEqual(codes(report), ["CPU_CHAIN_LIMITED"])
        self.assertEqual(round(report["preparing_share_pct"]), 24)

    def test_a_busy_card_with_nothing_standing_is_not_called_card_limited(self):
        report = analyze(window(27.6, 36.2, 7.2, 0.0, 4300, busy=95, hold=0.0) * 4)
        self.assertEqual(codes(report), ["UNDECIDED"])
        self.assertIn("LARP_CARD_TIMES=1", report["findings"][0]["message"])

    def test_a_log_without_the_card_clock_is_undecided_and_says_so(self):
        report = analyze(window(26.8, 37.4, 4.3, 0.1, 4870) * 4)
        self.assertEqual(codes(report), ["UNDECIDED"])
        self.assertIn("no card clock", report["findings"][0]["message"])

    def test_use_over_the_budget_is_reported_with_its_figures(self):
        log = window(20.2, 49.6, 7.3, 8.1, 6500, busy=99, use=6822, budget=6662) * 9 + window(
            21.0, 47.0, 7.0, 8.0, 6500, busy=99, use=6230, budget=6647
        )
        report = analyze(log)
        self.assertEqual(report["over_budget_pct"], 90)
        self.assertEqual((report["budget_low_mb"], report["use_high_mb"]), (6647, 6822))
        self.assertIn("OVER_CARD_BUDGET", codes(report))

    def test_pager_refusals_and_pipeline_waits(self):
        log = (
            window(27.0, 37.0, 7.0, 0.0, 4500, busy=95)
            + "2026-12-09T03:38:01.6Z  INFO larp_gpu::pager: streamed memory: 5461320 refusals of 1381286.4 MB in "
            "all for the title's budget and 0 of 0.0 MB for room in the arena in the last 60 s (in use 2407.0 MB of "
            "a 2407.0 MB budget, automatic for this card's memory)\n"
            "2026-12-09T03:24:55.1Z  INFO larp_gpu::pager: streamed memory: 277333 refusals of 41149.2 MB in all "
            "for the title's budget and 0 of 0.0 MB for room in the arena since the start (in use 2407.0 MB)\n"
            "2026-12-09T03:31:07.4Z  INFO larp_gpu::pipeline::make: pipeline: a draw or dispatch waited for its "
            "pipeline in play ms=680 made_by_this_thread=true compute=false\n"
        )
        report = analyze(log)
        self.assertEqual(report["pager_refusals_a_minute_median"], 5461320)
        self.assertEqual((report["pipeline_waits_in_play"], report["pipeline_wait_longest_ms"]), (1, 680))
        self.assertIn("PAGER_SPIN", codes(report))
        self.assertIn("PIPELINE_WAITS", codes(report))

    def test_inline_pipeline_wait_retains_identity_and_cumulative_cache_evidence(self):
        key = "7a" * 16
        log = (
            "INFO gpu: a draw or dispatch waited for its pipeline in play ms=1810 made_by_this_thread=true "
            f"compute=false lasting=false shaders=[mesh aa, pixel bb] nth=1 frame=900 pso={key} quad=false "
            "created_in_play=48 created_in_play_from_blob=48 from_blob_driver_ms=2100.4 from_blob_longest_ms=1807.4 "
            "created_in_play_compiled=0 compiled_driver_ms=0.0 compiled_longest_ms=0.0 blocked_ms_total=2102.23\n"
        )
        report = analyze(log)
        row, = report["pipeline_wait_records"]
        self.assertEqual((row["frame"], row["pso"], row["shaders"]), (900, key, "[mesh aa, pixel bb]"))
        self.assertFalse(row["quad"])
        self.assertEqual(row["totals"]["from_blob_longest_ms"], 1807.4)
        self.assertEqual(row["totals"]["created_in_play_compiled"], 0)
        self.assertNotIn("created_in_play_from_blob", row)
        self.assertIn("cumulative title-thread totals", render_text(report))
        self.assertIn("PIPELINE_WAITS", codes(report))  # No complete frame window.

    def test_pipeline_wait_parts_interleave_and_can_drop_independently(self):
        a, b = "a1" * 16, "b2" * 16
        head = "INFO gpu: a draw or dispatch waited for its pipeline in play"
        log = (
            f"INFO gpu: pipeline wait identity pso={a} frame=20 nth=1\n"
            f"INFO gpu: pipeline wait identity pso={b} frame=20 nth=2\n"
            f'{head} ms=300 made_by_this_thread=false compute=false lasting=false shaders="[mesh ff]" nth=2\n'
            f"{head} ms=744 made_by_this_thread=true compute=false lasting=false shaders=[mesh 11] nth=1\n"
            f"{head} (created in play) nth=1 quad=false base_pso=None created_in_play=6 "
            "created_in_play_from_blob=2 created_in_play_compiled=4\n"
            f"{head} (created in play) nth=2 quad=true base_pso={a}\n"
            "INFO gpu: pipeline wait driver totals nth=2 compiled_driver_ms=90 blocked_ms_total=2012\n"
            "INFO gpu: pipeline wait driver totals nth=1 compiled_driver_ms=79 from_blob_longest_ms=33.4\n"
            f"INFO gpu: pipeline wait identity pso={a} frame=77 nth=16\n"
            f"{head} ms=480 nth=32\n"
        )
        report = analyze(log)
        self.assertEqual((report["pipeline_waits_in_play"], report["pipeline_wait_longest_ms"]), (3, 744))
        second, first, sparse = report["pipeline_wait_records"]
        self.assertEqual((first["pso"], first["frame"], first["quad"]), (a, 20, False))
        self.assertEqual((second["pso"], second["base_pso"], second["shaders"]), (b, a, "[mesh ff]"))
        self.assertEqual(first["totals"]["compiled_driver_ms"], 79)
        self.assertEqual(first["totals"]["created_in_play_compiled"], 4)
        self.assertEqual(second["totals"]["blocked_ms_total"], 2012)
        self.assertNotIn("created_in_play_compiled", second["totals"])
        self.assertNotIn("pso", sparse)
        self.assertIn("sampled pipeline waits", render_text(report))

    def test_waiter_driver_calls_are_separate_from_all_time_counters(self):
        head = "INFO gpu: a draw or dispatch waited for its pipeline in play"
        details = "INFO gpu: pipeline wait title creations"
        log = (
            f"{head} ms=600 made_by_this_thread=true nth=1\n"
            f"{head} ms=300 made_by_this_thread=true nth=2\n"
            f"{head} ms=480 made_by_this_thread=false nth=3\n"
            f"{head} (created in play) nth=1 created_in_play_from_blob=700 created_in_play_compiled=64\n"
            f"{details} nth=2 wait_from_blob=0 wait_compiled=1 wait_blob_driver_us=0 wait_compile_driver_us=210123\n"
            f"{details} nth=1 wait_from_blob=1 wait_compiled=0 wait_blob_driver_us=599000 wait_compile_driver_us=0\n"
            f"{details} nth=3 wait_from_blob=1 wait_compiled=0 wait_blob_driver_us=265000 wait_compile_driver_us=0\n"
        )
        report = analyze(log)
        warm, cold, worker = report["pipeline_wait_records"]
        self.assertEqual(warm["totals"]["created_in_play_compiled"], 64)
        self.assertEqual(warm["title_creations"]["wait_compiled"], 0)
        self.assertEqual(warm["title_creations"]["wait_blob_driver_us"], 599000)
        self.assertEqual(cold["title_creations"]["wait_compile_driver_us"], 210123)
        self.assertNotIn("title_creations", worker)
        self.assertIn("successful driver calls by this waiter", render_text(report))

    def test_accepted_cached_creation_follows_its_own_wait(self):
        head = "INFO gpu: a draw or dispatch waited for its pipeline in play"
        details = "INFO gpu: pipeline wait accepted blobs"
        log = (
            f"{details} nth=2 wait_blob_file=0 wait_blob_memory=1 wait_blob_lookup_us=11 "
            "wait_blob_create_us=281900 wait_blob_other_scopes=0\n"
            f"{head} ms=600 made_by_this_thread=true nth=1\n"
            f"{head} ms=300 made_by_this_thread=true nth=2\n"
            "INFO gpu: pipeline wait title creations nth=1 wait_from_blob=2 wait_blob_driver_us=548000\n"
            f"{details} nth=1 wait_blob_file=1 wait_blob_memory=1 wait_blob_lookup_us=46000 "
            "wait_blob_create_us=539000 wait_blob_other_scopes=8\n"
        )
        report = analyze(log)
        first, second = report["pipeline_wait_records"]
        self.assertEqual(first["accepted_blobs"]["wait_blob_other_scopes"], 8)
        self.assertEqual(first["title_creations"]["wait_blob_driver_us"], 548000)
        self.assertEqual(second["accepted_blobs"]["wait_blob_memory"], 1)
        self.assertNotIn("title_creations", second)
        self.assertIn("lookup 46000 us, creation callback 539000 us", render_text(report))

    def test_accepted_blobs_require_complete_unambiguous_samples(self):
        head = "INFO gpu: a draw or dispatch waited for its pipeline in play ms=600 nth=1"
        detail = ("INFO gpu: pipeline wait accepted blobs nth=1 wait_blob_file=1 wait_blob_memory=0 "
                  "wait_blob_lookup_us=84 wait_blob_create_us=45000 wait_blob_other_scopes=0\n")
        calls = "INFO gpu: pipeline wait title creations nth=1 wait_from_blob=1 wait_blob_driver_us=45100\n"
        waited = head + " made_by_this_thread=true\n"
        for log in (
            waited + detail.replace(" nth=1", ""),
            waited + detail + detail,
            waited + detail.partition(" wait_blob_create_us=")[0],
            waited + detail.replace("file=1", "file=0"),
            waited + calls.replace("blob=1", "blob=2") + detail,
            waited + calls.replace("45100", "44999") + detail,
            detail + "INFO larp build next\n" + waited,
            head + " made_by_this_thread=false\n" + detail,
        ):
            with self.subTest(log=log):
                record, = analyze(log)["pipeline_wait_records"]
                self.assertNotIn("accepted_blobs", record)
                self.assertNotIn("wait_blob_file", record)

    def test_pipeline_waits_reject_untagged_duplicate_and_cross_run_details(self):
        head = "INFO gpu: a draw or dispatch waited for its pipeline in play"
        identity = "INFO gpu: pipeline wait identity pso=" + "d0" * 16 + " frame=30"
        log = (
            f"{identity}\n{head} ms=744 nth=1\n{head} ms=985 nth=2\n"
            f"{head} (created in play) quad=false created_in_play=6\n"
            f"{head} (created in play) quad=true created_in_play=6\n"
            f"{identity} nth=3\n{identity} nth=3\n{head} ms=344 nth=3\n"
            f"{identity} nth=4\n{head} ms=512 nth=4\n{head} ms=488 nth=4\n"
            f"{identity} nth=5\nINFO larp build next\n{head} ms=480 nth=5\n"
        )
        records = analyze(log)["pipeline_wait_records"]
        self.assertEqual(len(records), 6)
        self.assertTrue(all("totals" not in row and "pso" not in row and "quad" not in row for row in records))
        self.assertEqual(records[-1]["run"], 2)

    def test_split_warmup_missing_compile_count_is_not_assumed_warm(self):
        prefix = "2026-12-09T03:23:20Z INFO gpu: every queued one is made"
        start = f"{prefix} loaded_with_blob=6000 shared_live=0 skipped_with_blob=1000\n"
        makers = f"{prefix} (the makers) workers_making_s=1200 shader_cache_hits=1 shader_cache_misses=7\n"
        data = analyze(start + makers)
        self.assertIsNone(data["start"]["worker_ms_per_blob"])
        self.assertIn("1 hits, 7 misses", render_text(data))
        self.assertIsNone(analyze(start + "INFO larp build next\n" + makers)["start"])

    def test_split_start_counts_and_worker_timing(self):
        log = (
            "2026-12-09T03:22:30Z INFO gpu: creations in earlier runs are queued listed=7200\n"
            "2026-12-09T03:23:20Z INFO gpu: pipelines: every queued one is made, the title gets its input "
            "loaded_with_blob=6000 shared_live=33 skipped_with_blob=1000 created_without_blob=167\n"
            "2026-12-09T03:23:20Z INFO gpu: progress workers_making_s=1\n"
            "2026-12-09T03:23:21Z INFO gpu: pipelines: every queued one is made, the title gets its input "
            "(the makers) translating_s=8 workers_making_s=1200 shader_cache_hits=900 shader_cache_misses=2\n"
        )
        log += window(19.0, 52.0, 8.0, 0.7, 5900, busy=98)
        report = analyze(log)
        start = report["start"]
        self.assertEqual(start["seconds"], 50)
        self.assertEqual(start["shared_live"], 33)
        self.assertEqual(start["skipped_with_blob"], 1000)
        self.assertIsNone(start["worker_ms_per_blob"])
        self.assertNotIn("SLOW_PIPELINE_LOADS", codes(report))
        self.assertIn("6000 from blobs, 167 created without a blob", render_text(report))
        self.assertIn("900 hits, 2 misses", render_text(report))
        partial = analyze(log.replace(" shader_cache_misses=2", ""))
        self.assertIn("900 hits, unreported misses", render_text(partial))
        warm = analyze(log.replace("created_without_blob=167", "created_without_blob=0"))
        self.assertEqual(warm["start"]["worker_ms_per_blob"], 200)
        self.assertIn("SLOW_PIPELINE_LOADS", codes(warm))
        self.assertIsNone(analyze(log.split("progress")[0])["start"])

    def test_first_start_without_blobs(self):
        log = "2026-12-09T03:23:20Z INFO gpu: every queued one is made loaded_with_blob=0 " \
              "created_without_blob=123 workers_making_s=10"
        report = analyze(log)
        self.assertIsNone(report["start"]["worker_ms_per_blob"])
        self.assertIn("123 created without a blob", render_text(report))

    def test_the_start_s_pipeline_loads(self):
        log = (
            "2026-12-09T03:22:31.557891Z  INFO larp_gpu::pipeline::make: pipelines: those of the title's creations "
            "in earlier runs are queued listed=88567 queued=88567 ms=1261\n"
            "2026-12-09T03:24:27.221289Z  INFO larp_gpu::pipeline::make: pipelines: every queued one is made, the "
            "title gets its input made=89041 resident_graphics=3539 loaded_with_blob=6221 skipped_with_blob=82820 "
            "translating_s=181.8 waiting_for_translations_s=67.6 workers_making_s=1348.5 pipeline_queue_peak=88430\n"
            + window(19.0, 52.0, 8.0, 0.7, 5900, busy=98)
        )
        report = analyze(log)
        self.assertEqual(report["start"], {"seconds": 115.7, "loaded_with_blob": 6221, "skipped_with_blob": 82820, "worker_ms_per_blob": 216.8})
        self.assertIn("SLOW_PIPELINE_LOADS", codes(report))
        self.assertFalse(report["shader_heap_line"])

    def test_colour_codes_of_the_regular_build_are_removed(self):
        plain = window(27.0, 37.0, 7.0, 0.0, 4500, busy=60)
        coloured = plain.replace(" INFO ", " \x1b[32m INFO\x1b[0m ").replace("larp_gpu::host:", "\x1b[2mlarp_gpu::host\x1b[0m\x1b[2m:\x1b[0m")
        self.assertEqual(analyze(coloured)["in_world"], 1)

    def test_a_log_without_an_ab_switch_has_no_ab(self):
        report = analyze(window(29.1, 34.4, 8.3, 0.0, 8700, busy=60) * 4)
        self.assertIsNone(report["ab"])
        self.assertNotIn("A/B", render_text(report))

    def test_an_ab_run_is_scored_by_phase_and_by_adjacent_pairs(self):
        # Raised first (the patch starts raised), then alternating: the switch costs 3 ms, and the run slows
        # by 0.5 ms a window. Pairs with a first see 3.5, those with b first 2.5; their mean is the 3.
        log = ""
        for k in range(8):
            raised = k % 2 == 0
            ms = (30.0 if raised else 33.0) + 0.5 * k
            log += ab_window(k, ms, phase(raised))
        report = analyze(log)
        ab = report["ab"]
        self.assertEqual(ab["switch"], "LARP_OPT_RECORD_PRIORITY")
        self.assertEqual((ab["a"], ab["b"]), ("raised", "as the title made them"))
        self.assertEqual((ab["phases"]["raised"]["windows"], ab["phases"]["as the title made them"]["windows"]), (4, 4))
        self.assertEqual(ab["pairs"], 7)
        self.assertAlmostEqual(ab["pair_ms_diff_a_first_median"], 3.5)
        self.assertAlmostEqual(ab["pair_ms_diff_b_first_median"], 2.5)
        self.assertAlmostEqual(ab["pair_ms_diff"], 3.0)
        self.assertEqual(ab["pair_draws_diff_median"], 0)
        self.assertEqual(ab["pairs_b_faster_pct"], 0)
        text = render_text(report)
        self.assertIn("A/B of LARP_OPT_RECORD_PRIORITY", text)
        self.assertIn("7 adjacent pairs, b minus a +3.0 ms a frame (a first +3.5 from 4, b first +2.5 from 3)", text)

    def test_ab_pairs_skip_windows_out_of_the_world(self):
        # A menu window between two of the world breaks the pair; the next two in the world make one.
        log = (
            ab_window(0, 30.0, phase(True))
            + ab_window(1, 16.7, phase(False), draws=90)
            + ab_window(2, 30.0, phase(True))
            + ab_window(3, 32.0, phase(False))
        )
        ab = analyze(log)["ab"]
        self.assertEqual(ab["pairs"], 1)
        self.assertEqual(ab["phases"]["as the title made them"]["windows"], 1)
        self.assertAlmostEqual(ab["pair_ms_diff"], 2.0)
        self.assertIsNone(ab["pair_ms_diff_b_first_median"])

    def test_cpp_previous_and_next_and_one_order(self):
        log = ab_window(0, 32.0, phase(False, cpp=True)) + ab_window(1, 30.0, phase(True, cpp=True))
        report = analyze(log)
        ab = report["ab"]
        self.assertEqual(ab["switch"], "LARP_NEO_RECORD_PRIORITY")
        self.assertEqual((ab["a"], ab["b"]), ("as the title made them", "raised"))
        self.assertEqual((ab["pairs"], ab["pairs_a_first"], ab["pairs_b_first"]), (1, 1, 0))
        self.assertEqual(ab["pair_ms_diff"], -2.0)
        self.assertIn("Only one order", render_text(report))

    def test_multiple_switches_do_not_share_phases_or_pairs(self):
        log = (ab_window(0, 30.0, phase(True)) + ab_window(1, 32.0, phase(False))
               + ab_window(2, 28.0, phase(True, cpp=True)) + ab_window(3, 27.0, phase(False, cpp=True)))
        report = analyze(log)
        self.assertIsNone(report["ab"])
        self.assertEqual([(r["switch"], r["pairs"], r["pair_ms_diff"]) for r in report["ab_runs"]],
                         [("LARP_OPT_RECORD_PRIORITY", 1, 2.0), ("LARP_NEO_RECORD_PRIORITY", 1, -1.0)])
        self.assertEqual(render_text(report).count("A/B of "), 2)
        simultaneous = analyze(ab_window(0, 30.0, phase(True), phase(False, cpp=True))
                               + ab_window(1, 31.0, phase(False), phase(True, cpp=True)))
        self.assertIsNone(simultaneous["ab"])
        self.assertIn("simultaneous", render_text(simultaneous))

    def test_ab_rejects_duplicate_ambiguous_and_incomplete_phases(self):
        for bad in [phase(False) * 2, phase(False) + phase(True), phase(False).split(", raised")[0] + "\n",
                    phase(False).replace(", raised from", ", as the title made them from")]:
            with self.subTest(marker=bad):
                log = ab_window(0, 30.0, phase(True)) + ab_window(1, 32.0, bad) + ab_window(2, 33.0, phase(False))
                report = analyze(log)
                self.assertEqual(report["ab"]["pairs"], 0)
                self.assertIn("invalid transitions", render_text(report))
        log = ab_window(0, 30.0, phase(True)) + ab_window(1, 32.0, phase(False).replace("raised", "other"))
        self.assertIsNone(analyze(log)["ab"])

    def test_ab_rejects_incomplete_and_missing_windows(self):
        x = ab_window(0, 30.0, phase(True))
        y = ab_window(2, 33.0, phase(False))
        broken = ab_window(1, 31.0, phase(False)).splitlines(keepends=True)
        for middle in ["", ab_window(1, 31.0), broken[0], "".join(broken[1:]), broken[0] + broken[-1],
                       ab_window(1, 31.0, phase(True)).replace(" fps,", " [missing],")]:
            with self.subTest(middle=middle):
                self.assertEqual(analyze(x + middle + y)["ab"]["pairs"], 0)
        self.assertEqual(analyze(x + ab_window(0, 33.0, phase(False)))["ab"]["pairs"], 0)
        self.assertIsNone(analyze(x + broken[-1])["ab"])
        self.assertIsNone(analyze(x + "".join(broken[1:]))["ab"])

    def test_ab_breaks_at_restart_and_time_reversal(self):
        first = ab_window(0, 30.0, phase(True)) + ab_window(1, 32.0, phase(False))
        second = ab_window(2, 30.0, phase(True)) + ab_window(3, 37.0, phase(False))
        startup = "INFO gpu: larp build neo-t9\n" * 2
        for log in (first + startup + second, second + first):
            reports = analyze(log)["ab_runs"]
            self.assertEqual([(r["run"], r["pairs"]) for r in reports], [(1, 1), (2, 1)])
        self.assertIsNone(analyze(ab_window(0, 30.0, phase(True)) + startup + ab_window(1, 32.0, phase(False)))["ab"])

    def test_ab_does_not_pair_same_phase_or_inconsistent_transitions(self):
        log = (ab_window(0, 30.0, phase(True)) + ab_window(1, 31.0, phase(True))
               + ab_window(2, 34.0, phase(False)))
        self.assertEqual(analyze(log)["ab"]["pairs"], 1)
        other = "LARP_OTHER"
        uncertain = (ab_window(0, 30.0, phase(True, switch=other))
                     + ab_window(1, 32.0, phase(False, switch=other).replace("raised", "third")))
        self.assertIsNone(analyze(uncertain)["ab"])

    def test_ab_even_order_uses_the_mean_of_both_middle_differences(self):
        log = "".join(ab_window(i, ms, phase(i % 2 == 0)) for i, ms in enumerate([30.0, 31.0, 30.0, 35.0]))
        ab = analyze(log)["ab"]
        self.assertEqual((ab["pairs"], ab["pair_ms_diff_a_first_median"], ab["pair_ms_diff"]), (3, 3.0, 2.0))

    def test_text_and_cli_json(self):
        log_text = window(29.1, 34.4, 8.3, 0.0, 8700, busy=60) * 2
        self.assertIn("[CPU_CHAIN_LIMITED]", render_text(analyze(log_text)))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "play.log"
            log.write_text(log_text, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(TOOL), str(log), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed[0]["log"], "play.log")
        self.assertEqual(parsed[0]["findings"][0]["code"], "CPU_CHAIN_LIMITED")


if __name__ == "__main__":
    unittest.main()

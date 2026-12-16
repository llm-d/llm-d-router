import argparse
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import run_nightly_perf as perf
import trend


SAMPLE_SUMMARY_REPORT = {
    "benchmark_time_seconds": 315.42,
    "load_summary": {
        "count": 3015,
        "schedule_delay": {"mean": 0.002, "median": 0.001, "p90": 0.004, "p95": 0.006, "p99": 0.01},
    },
    "successes": {
        "count": 3000,
        "latency": {
            "request_latency": {"mean": 1.25, "min": 0.5, "max": 3.0, "median": 1.2, "p90": 1.8, "p95": 2.1, "p99": 2.7},
            "normalized_time_per_output_token": {"mean": 0.012, "median": 0.011, "p90": 0.015, "p95": 0.017, "p99": 0.02},
            "time_per_output_token": {"mean": 0.011, "min": 0.005, "max": 0.03, "median": 0.01, "p90": 0.014, "p95": 0.016, "p99": 0.019},
            "time_to_first_token": {"mean": 0.045, "min": 0.01, "max": 0.2, "median": 0.04, "p90": 0.075, "p95": 0.095, "p99": 0.14},
            "inter_token_latency": {"mean": 0.0105, "min": 0.001, "max": 0.05, "median": 0.01, "p90": 0.013, "p95": 0.015, "p99": 0.018},
        },
        "throughput": {
            "input_tokens_per_sec": 95110.5,
            "output_tokens_per_sec": 9511.2,
            "total_tokens_per_sec": 104621.7,
            "requests_per_sec": 9.5112,
        },
    },
    "failures": {
        "count": 15,
        "request_latency": None,
        "prompt_len": None,
    },
}


def sample_pod_log(summary=None):
    if summary is None:
        summary = SAMPLE_SUMMARY_REPORT
    return (
        "INFO Stage 0 - run started\n"
        "INFO Stage 1 - run started\n"
        "=== START_SUMMARY ===\n"
        f"{json.dumps(summary, indent=2)}\n"
        "=== END_SUMMARY ===\n"
        "=== START_STAGE_0 ===\n"
        '{"benchmark_time_seconds": 15.0}\n'
        "=== END_STAGE_0 ===\n"
    )


class InferencePerfExtractionTests(unittest.TestCase):
    def test_extracts_ttft_tpot_itl_throughput_and_success_rate_in_ms(self):
        summary = perf.parse_inference_perf_summary(sample_pod_log())
        metrics = perf.extract_client_metrics(summary)
        self.assertIsNotNone(metrics)

        self.assertAlmostEqual(metrics["ttft_ms"]["p50"], 40.0)
        self.assertAlmostEqual(metrics["ttft_ms"]["p90"], 75.0)
        self.assertAlmostEqual(metrics["ttft_ms"]["p95"], 95.0)
        self.assertAlmostEqual(metrics["ttft_ms"]["p99"], 140.0)
        self.assertAlmostEqual(metrics["ttft_ms"]["mean"], 45.0)

        self.assertAlmostEqual(metrics["tpot_ms"]["p50"], 10.0)
        self.assertAlmostEqual(metrics["tpot_ms"]["p95"], 16.0)
        self.assertAlmostEqual(metrics["tpot_ms"]["p99"], 19.0)
        self.assertAlmostEqual(metrics["tpot_ms"]["mean"], 11.0)

        self.assertAlmostEqual(metrics["itl_ms"]["p50"], 10.0)
        self.assertAlmostEqual(metrics["itl_ms"]["p95"], 15.0)
        self.assertAlmostEqual(metrics["itl_ms"]["p99"], 18.0)

        self.assertAlmostEqual(metrics["request_latency_ms"]["p50"], 1200.0)

        self.assertAlmostEqual(metrics["throughput"]["requests_per_sec"], 9.5112)
        self.assertAlmostEqual(metrics["throughput"]["output_tokens_per_sec"], 9511.2)
        self.assertAlmostEqual(metrics["throughput"]["input_tokens_per_sec"], 95110.5)
        self.assertAlmostEqual(metrics["throughput"]["total_tokens_per_sec"], 104621.7)

        self.assertEqual(metrics["requests"]["success_count"], 3000)
        self.assertEqual(metrics["requests"]["failure_count"], 15)
        self.assertAlmostEqual(metrics["requests"]["success_rate_pct"], 3000 / 3015 * 100.0)
        self.assertNotIn("goodput", metrics)

    def test_extracts_goodput_when_emitted(self):
        with_goodput = json.loads(json.dumps(SAMPLE_SUMMARY_REPORT))
        with_goodput["successes"]["goodput_metrics"] = {
            "goodput_percentage": 96.5,
            "request_goodput": 9.18,
            "token_goodput": 100950.0,
            "good_requests": 2909,
            "total_requests": 3015,
        }
        metrics = perf.extract_client_metrics(with_goodput)
        self.assertEqual(
            metrics["goodput"],
            {
                "goodput_percentage": 96.5,
                "request_goodput": 9.18,
                "token_goodput": 100950.0,
            },
        )

    def test_missing_or_malformed_report_warns_and_returns_none(self):
        for bad_log in ("", "no summary markers here\n", "=== START_SUMMARY ===\n{bad json\n=== END_SUMMARY ===\n"):
            with self.subTest(bad_log=bad_log):
                stderr = io.StringIO()
                with mock.patch.object(perf.sys, "stderr", stderr):
                    self.assertIsNone(perf.parse_inference_perf_summary(bad_log))
                self.assertIn("Warning:", stderr.getvalue())

    def test_collect_inference_perf_logs_warns_and_returns_none_on_kubectl_error(self):
        failed = perf.subprocess.CompletedProcess(
            args="kubectl logs -n ns pod",
            returncode=1,
            stdout="",
            stderr="pod not found\n",
        )
        stderr = io.StringIO()
        with (
            mock.patch.object(perf, "run_cmd", return_value=failed),
            mock.patch.object(perf.sys, "stderr", stderr),
        ):
            self.assertIsNone(perf.collect_inference_perf_logs("ns", "pod"))
        self.assertIn("pod not found", stderr.getvalue())

    def test_partial_report_warns_about_missing_expected_fields(self):
        partial = {
            "successes": {
                "count": 10,
                "latency": {"time_to_first_token": None},
                "throughput": {"requests_per_sec": 2.0},
            },
            "failures": {"count": 0},
        }
        stderr = io.StringIO()
        with mock.patch.object(perf.sys, "stderr", stderr):
            metrics = perf.extract_client_metrics(partial)
        self.assertIsNotNone(metrics)
        self.assertEqual(metrics["throughput"], {"requests_per_sec": 2.0})
        self.assertIn("successes.latency.time_to_first_token", stderr.getvalue())
        self.assertIn("successes.latency.time_per_output_token", stderr.getvalue())
        self.assertIn("successes.throughput.output_tokens_per_sec", stderr.getvalue())

    def test_main_records_client_metrics_from_pod_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mocks = {}
            for name in (
                "create_namespace",
                "setup_hf_secret",
                "setup_perf_sa",
                "deploy_simulators",
                "deploy_epp",
                "cleanup_namespace",
            ):
                mocks[name] = mock.patch.object(perf, name)
            target_path = Path(perf.__file__).resolve().parent / "config" / "targets" / "optimized-baseline-job1.yaml"
            before = {"count": 100, "sum": 0.5, "buckets": {"+Inf": 100, "0.1": 100, "0.001": 50, "0.01": 90}}
            after = {"count": 200, "sum": 1.5, "buckets": {"+Inf": 200, "0.1": 200, "0.001": 100, "0.01": 180}}

            with (
                mocks["create_namespace"],
                mocks["setup_hf_secret"],
                mocks["setup_perf_sa"],
                mocks["deploy_simulators"],
                mocks["deploy_epp"],
                mocks["cleanup_namespace"],
                mock.patch.object(perf, "print"),
                mock.patch.object(perf, "Thread"),
                mock.patch.object(perf.time, "sleep"),
                mock.patch.object(perf, "stop_monitoring", False),
                mock.patch.object(perf, "get_epp_pod_name", return_value="epp-pod"),
                mock.patch.object(perf, "get_container_images", return_value=["epp:pinned"]),
                mock.patch.object(perf, "get_container_image_ids", return_value={"epp": "epp@sha256:aaa"}),
                mock.patch.object(perf, "sample_resources", return_value={"epp": {"cpu": 10, "mem": 20}}),
                mock.patch.object(perf, "scrape_scheduler_metrics", side_effect=(before, after)),
                mock.patch.object(perf, "run_benchmark", return_value="inference-perf-job-xyz"),
                mock.patch.object(perf, "collect_inference_perf_logs", return_value=sample_pod_log()),
                mock.patch.object(
                    perf.sys,
                    "argv",
                    [
                        "run_nightly_perf.py",
                        "--gcp-project",
                        "offline-project",
                        "--results-dir",
                        str(tmp_dir),
                        "--target",
                        str(target_path),
                    ],
                ),
            ):
                perf.main()

            records = list((tmp_dir / "runs" / "optimized-baseline-job1").glob("*.json"))
            self.assertEqual(len(records), 1)
            record = json.loads(records[0].read_text())
            self.assertAlmostEqual(record["client_metrics"]["ttft_ms"]["p95"], 95.0)
            self.assertAlmostEqual(record["client_metrics"]["tpot_ms"]["p50"], 10.0)
            self.assertAlmostEqual(record["client_metrics"]["throughput"]["requests_per_sec"], 9.5112)


class ClientMetricsTrendTests(unittest.TestCase):
    TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "targets", "optimized-baseline-job1.yaml")
    CONFIG = trend.load_trend_config(TARGET)

    def make_record(self, day, with_client=True, ttft_p95=95.0, rps=9.5):
        record = {
            "schema_version": trend.RUN_RECORD_SCHEMA_VERSION,
            "test_name": self.CONFIG.target_id,
            "started_at": f"2026-10-{day:02d}T09:00:00Z",
            "status": "SUCCESS",
            "target": {"id": self.CONFIG.target_id, "digest": "digest-a", "router_config_sha256": "a" * 64, "setup": {}},
            "provenance": {"epp_commit": f"commit{day:02d}", "images": [], "image_ids": {}},
            "containers": {
                "epp": {"idle_cpu_m": 200, "idle_mem_mib": 25, "peak_cpu_m": 2000, "peak_mem_mib": 70},
                "envoy-proxy": {"idle_cpu_m": 30, "idle_mem_mib": 17, "peak_cpu_m": 2500, "peak_mem_mib": 50},
                "TOTAL": {"idle_cpu_m": 230, "idle_mem_mib": 42, "peak_cpu_m": 4500, "peak_mem_mib": 120},
            },
            "scheduler_latency_ms": {"p50": 3.5, "p95": 9.0, "p99": 16.0, "mean": 4.0},
        }
        if with_client:
            record["client_metrics"] = {
                "ttft_ms": {"p50": 40.0, "p90": 75.0, "p95": ttft_p95, "p99": 140.0, "mean": 45.0},
                "tpot_ms": {"p50": 10.0, "p95": 16.0, "p99": 19.0, "mean": 11.0},
                "itl_ms": {"p50": 10.0, "p95": 15.0, "p99": 18.0},
                "throughput": {"requests_per_sec": rps, "output_tokens_per_sec": rps * 1000.0},
                "requests": {"success_count": 3000, "failure_count": 0, "success_rate_pct": 100.0},
            }
        return record

    def test_mixed_legacy_and_client_metric_runs_degrade_gracefully(self):
        records = [self.make_record(day, with_client=False) for day in range(9, 17)]
        records.append(self.make_record(17, with_client=True))
        verdict = trend.evaluate(records, self.CONFIG)
        self.assertEqual(verdict["status"], "ok")
        by_name = {m["name"]: m for m in verdict["metrics"]}
        self.assertEqual(by_name["epp peak CPU (m)"]["verdict"], "within threshold")
        self.assertEqual(by_name["client TTFT p95 (ms)"]["verdict"], "insufficient baseline")
        self.assertAlmostEqual(by_name["client TTFT p95 (ms)"]["tonight"], 95.0)
        self.assertIsNone(by_name["client TTFT p95 (ms)"]["previous"])
        self.assertIn("| client TTFT p95 (ms) | 95.00 | - | - |", trend.render_summary(verdict))

    def test_client_metric_comparison_when_baseline_has_client_metrics(self):
        records = [self.make_record(day, with_client=True) for day in range(9, 16)]
        records.append(self.make_record(16, with_client=True, ttft_p95=130.0, rps=8.0))
        records.append(self.make_record(17, with_client=True, ttft_p95=135.0, rps=8.1))
        verdict = trend.evaluate(records, self.CONFIG)
        self.assertEqual(verdict["status"], "ok")  # report-only (alerts: false)
        by_name = {m["name"]: m for m in verdict["metrics"]}
        self.assertEqual(by_name["client TTFT p95 (ms)"]["verdict"], "over threshold, report only")
        self.assertEqual(by_name["client throughput (req/s)"]["verdict"], "over threshold, report only")


if __name__ == "__main__":
    unittest.main()

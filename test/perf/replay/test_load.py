"""Tests of the replay runner's schedule.

A comparison across router builds is only meaningful while every build receives
the same requests at the same times, so these guard that property rather than
the measurements taken from it.
"""

import os
import unittest

import experiment
import load

PROFILE = dict(rate=5.0, burst_rate=15.0, burst_start=10.0, burst_len=5.0,
               duration=30.0)


class ArrivalScheduleTests(unittest.TestCase):
    def test_same_seed_replays_the_same_schedule(self):
        first = load.arrivals(seed=1234, **PROFILE)
        second = load.arrivals(seed=1234, **PROFILE)
        self.assertEqual(first, second)
        self.assertGreater(len(first), 0)

    def test_another_seed_draws_another_schedule(self):
        # Without this, a schedule that ignored its inputs would satisfy the
        # replay test above.
        first = load.arrivals(seed=1234, **PROFILE)
        other = load.arrivals(seed=4321, **PROFILE)
        self.assertNotEqual([t for t, _ in first], [t for t, _ in other])

    def test_request_indices_count_from_zero_without_gaps(self):
        # experiment.py and the per-request records join on this index, and a
        # build is compared against another by it.
        schedule = load.arrivals(seed=7, **PROFILE)
        self.assertEqual([i for _, i in schedule], list(range(len(schedule))))

    def test_arrivals_rise_inside_the_burst_window(self):
        schedule = load.arrivals(seed=99, **PROFILE)
        start, end = PROFILE["burst_start"], PROFILE["burst_start"] + PROFILE["burst_len"]
        inside = [t for t, _ in schedule if start <= t < end]
        before = [t for t, _ in schedule if t < start]
        self.assertGreater(len(inside) / PROFILE["burst_len"],
                           2.0 * len(before) / start)

    def test_arrivals_stay_within_the_requested_duration(self):
        schedule = load.arrivals(seed=11, **PROFILE)
        self.assertTrue(all(0.0 <= t < PROFILE["duration"] for t, _ in schedule))

    def test_arrivals_rise_with_the_rate(self):
        slow = load.arrivals(seed=5, **{**PROFILE, "rate": 2.0, "burst_rate": 2.0})
        fast = load.arrivals(seed=5, **{**PROFILE, "rate": 20.0, "burst_rate": 20.0})
        self.assertGreater(len(fast), 3 * len(slow))


class PromptTests(unittest.TestCase):
    def test_same_index_yields_the_same_prompt(self):
        self.assertEqual(load.prompt_for(42, 20), load.prompt_for(42, 20))

    def test_distinct_indices_yield_distinct_prompts(self):
        # Shared prefixes would let the prefix cache serve later requests from
        # an earlier one's blocks, which is the opposite of saturating prefill.
        prompts = {load.prompt_for(i, 20) for i in range(50)}
        self.assertEqual(len(prompts), 50)

    def test_prompts_diverge_within_the_first_few_characters(self):
        # Distinctness is not enough: prompts sharing a long prefix let the
        # prefix cache serve a later request from an earlier one's blocks, so
        # prefill stops doing the work the measurement is about.
        first, second = load.prompt_for(1, 200), load.prompt_for(2, 200)
        shared = len(os.path.commonprefix([first, second]))
        self.assertLess(shared, 32)

    def test_prompt_length_follows_the_token_count(self):
        short = load.prompt_for(1, 10)
        long = load.prompt_for(1, 200)
        self.assertGreater(len(long), 5 * len(short))


class ReportingTests(unittest.TestCase):
    def test_percentile_picks_an_element_of_the_input(self):
        values = [5.0, 1.0, 4.0, 2.0, 3.0]
        self.assertEqual(load.pct(values, 0.0), 1.0)
        self.assertEqual(load.pct(values, 0.99), 5.0)

    def test_percentile_of_nothing_is_not_a_number(self):
        self.assertNotEqual(load.pct([], 0.5), load.pct([], 0.5))

    def test_failure_reasons_group_across_request_ids(self):
        first = load.normalize(
            'internal error (request_id: b57b375b-1506-4e09-8899-7d72af747bdf)')
        second = load.normalize(
            'internal error (request_id: c12890eb-2da8-444b-95d5-f943d4f1f5b3)')
        self.assertEqual(first, second)

    def test_failure_reasons_keep_distinct_causes_apart(self):
        self.assertNotEqual(load.normalize("client-timeout"),
                            load.normalize("upstream returned HTTP 500"))


class ClassifyTests(unittest.TestCase):
    @staticmethod
    def rec(done=None, tokens=0):
        return {"done": done, "tokens": tokens}

    def test_a_response_with_tokens_is_served(self):
        served, empty, failed = load.classify([self.rec(done=0.5, tokens=50)])
        self.assertEqual((len(served), len(empty), len(failed)), (1, 0, 0))

    def test_a_response_with_no_tokens_is_not_served(self):
        # A declined expired read closes cleanly and returns nothing, so the
        # transport reports success for a request that was never answered.
        served, empty, failed = load.classify([self.rec(done=0.02, tokens=0)])
        self.assertEqual((len(served), len(empty), len(failed)), (0, 1, 0))

    def test_a_request_that_never_completed_is_failed(self):
        served, empty, failed = load.classify([self.rec(done=None, tokens=0)])
        self.assertEqual((len(served), len(empty), len(failed)), (0, 0, 1))

    def test_every_record_lands_in_exactly_one_bucket(self):
        records = [self.rec(done=0.5, tokens=50), self.rec(done=0.02, tokens=0),
                   self.rec(done=None, tokens=0), self.rec(done=0.7, tokens=1)]
        served, empty, failed = load.classify(records)
        self.assertEqual(len(served) + len(empty) + len(failed), len(records))

    def test_an_empty_response_stays_out_of_the_latency_percentiles(self):
        # An empty response returns fast, so including it would let a build
        # that starves more requests report a lower p50.
        records = [self.rec(done=1.0, tokens=50), self.rec(done=0.01, tokens=0)]
        served, _, _ = load.classify(records)
        self.assertEqual([r["done"] for r in served], [1.0])


class EngineCounterTests(unittest.TestCase):
    def test_a_counter_is_read_under_either_spelling(self):
        # prometheus_client appends _total, so which spelling an engine
        # publishes depends on the frontend that registered the counter.
        suffixed = 'vllm:nixl_num_kv_expired_reqs_total{engine="0"} 18.0'
        bare = 'vllm:nixl_num_kv_expired_reqs{engine="0"} 18.0'
        for text in (suffixed, bare):
            found = experiment.engine_counters(text)
            self.assertEqual(found.get("vllm:nixl_num_kv_expired_reqs"), 18.0)

    def test_the_created_gauge_is_not_read_as_the_counter(self):
        text = 'vllm:nixl_num_kv_expired_reqs_created{engine="0"} 1.79e+09'
        self.assertNotIn("vllm:nixl_num_kv_expired_reqs",
                         experiment.engine_counters(text))

    def test_declined_expired_reads_is_collected(self):
        text = 'vllm:nixl_num_declined_expired_reads_total{engine="0"} 18.0'
        found = experiment.engine_counters(text)
        self.assertEqual(found.get("vllm:nixl_num_declined_expired_reads"), 18.0)


if __name__ == "__main__":
    unittest.main()

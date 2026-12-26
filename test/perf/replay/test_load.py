"""Tests of the replay runner's schedule.

A comparison across router builds is only meaningful while every build receives
the same requests at the same times, so these guard that property rather than
the measurements taken from it.
"""

import os
import unittest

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


if __name__ == "__main__":
    unittest.main()

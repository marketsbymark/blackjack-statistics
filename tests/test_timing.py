"""Cash, clock, denominator and first-passage regression tests."""
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bankroll_sim import (SimParams, check_results, complete_rounds, excel_path_count, session_frame,
                          simulate, stop_timeline, wilson_interval, write_excel)


class ScriptedShoe:
    def __init__(self, cards):
        self.cards = iter(cards)

    def draw(self):
        return next(self.cards)

    def ensure_cards(self):
        pass


WIN = [10, 10, 10, 7]
LOSS = [10, 10, 7, 9]
PUSH = [10, 10, 7, 7]
NATURAL = [1, 9, 10, 9]


class TimingTests(unittest.TestCase):
    def deal(self, p, *sequences):
        with patch("bankroll_sim.Shoe", side_effect=[ScriptedShoe(s) for s in sequences]):
            return simulate(p)

    def test_blackjack_payout_and_half_bet_remainder(self):
        p = SimParams(37.50, 75, .75, 1, 5, 0)
        r = self.deal(p, NATURAL + LOSS*3)  # no cards for a fifth round
        np.testing.assert_array_equal(r.sample_paths[0], [75, 131.25, 93.75, 56.25, 18.75, 18.75])
        self.assertEqual(r.blackjacks_total, 1)
        self.assertEqual(r.hands_played_total, 4)
        self.assertEqual(r.ruined.sum(), 1)
        self.assertEqual(session_frame(p, r).first_stop_minutes[0], 3)
        np.testing.assert_array_equal(stop_timeline(p, r).new_stops, [0, 0, 0, 0, 1, 0])

    def test_user_minimum_governs_stop_and_no_resizing(self):
        p = SimParams(75, 150, .75, 1, 6, 0)
        r = self.deal(p, NATURAL + LOSS*3)
        self.assertEqual(r.ending_bankroll[0], 37.50)
        self.assertTrue(r.ruined[0])
        self.assertEqual(r.ttl_hands[0], 4)

    def test_odd_cent_blackjack_and_exact_threshold(self):
        p = SimParams(25.02, 25.02, 1., 1, 5, 1)
        r = self.deal(p, PUSH + NATURAL + LOSS*2)
        np.testing.assert_array_equal(r.sample_paths[0], [25.02, 25.02, 62.55, 37.53, 12.51, 12.51])

    def test_first_stop_is_inclusive_at_boundary_and_excludes_survivors(self):
        p = SimParams(25, 25, 15, 4, 4, 1, session_hours=1.)
        r = self.deal(p, LOSS, PUSH+LOSS, PUSH*3+LOSS, WIN*4)
        t = stop_timeline(p, r, 30)
        np.testing.assert_array_equal(t.new_stops, [0, 2, 1])
        np.testing.assert_array_equal(t.new_share_all, [0, .5, .25])
        np.testing.assert_array_equal(t.stopped_share_all, [0, .5, .75])
        np.testing.assert_array_equal(t.still_funded, [4, 2, 1])
        self.assertAlmostEqual(t.new_share_all.sum(), .75)
        self.assertTrue(pd.isna(session_frame(p, r).first_stop_round.iloc[3]))
        self.assertEqual(session_frame(p, r).first_stop_round.iloc[2], 4)
        stream = io.BytesIO()
        write_excel(p, r, stream)
        book = pd.read_excel(stream, sheet_name=None)
        for tab in ("Stop_Timeline", "Stops_by_Round"):
            self.assertEqual(book[tab].new_stops.sum(), 3)
            self.assertEqual(book[tab].new_share_all.sum(), .75)
        np.testing.assert_array_equal(book["TTL_Distribution"]["count"], [0, 1, 1, 0, 1])
        self.assertEqual(book["Sessions"].gone_broke.sum(), 3)
        self.assertEqual(book["Sessions"].net.sum(), 25)

    def test_no_starting_wager_counts_once_at_zero(self):
        for cash in (0, 18.75, 24.99):
            p = SimParams(25, cash, .75, 5, 60, 1)
            r = simulate(p)
            t = stop_timeline(p, r, 30)
            np.testing.assert_array_equal(t.new_stops, [5, 0, 0])
            np.testing.assert_array_equal(t.stopped_share_all, [1, 1, 1])
            self.assertEqual(t.through_minute.iloc[-1], 45)
            self.assertEqual(r.ending_bankroll.sum(), cash*5)

    def test_exact_decimal_clock_and_no_future_durations(self):
        self.assertEqual(complete_rounds(2.25, .54), 250)
        self.assertEqual(complete_rounds(1.75, .14), 750)
        self.assertEqual(complete_rounds(1, .54), 111)
        p = SimParams(25, 25, .54, 1, 250, 1, session_hours=2.25)
        r = self.deal(p, PUSH*249 + LOSS)
        t = stop_timeline(p, r, 30)
        self.assertEqual(t.through_minute.iloc[-1], 135)
        self.assertEqual(t.new_stops.iloc[-1], 1)
        self.assertEqual(t.stopped_to_date.iloc[-2], 0)
        p = SimParams(25, 25, 7., 1, 8, 1, session_hours=.99)
        self.assertEqual(list(p.checkpoints()), [])
        r = self.deal(p, WIN*8)
        self.assertEqual(stop_timeline(p, r, 15).new_stops.sum(), 0)
        p.session_hours = 2
        with self.assertRaises(ValueError):
            simulate(p)

    def test_wilson_at_endpoints_and_center(self):
        self.assertEqual(wilson_interval(0, 100)[0], 0)
        self.assertEqual(wilson_interval(100, 100)[1], 1)
        np.testing.assert_allclose(wilson_interval(390, 1000), [.3602454, .4205965], atol=1e-6)

    def test_reject_corrupted_cash_and_counts(self):
        p = SimParams(25., 500, .75, 3, 4, 1)
        r = simulate(p)
        r.ending_bankroll[0] += .01
        with self.assertRaises(ArithmeticError):
            check_results(p, r)
        r = simulate(p)
        r.ttl_hands[0] -= 1
        with self.assertRaises(ArithmeticError):
            check_results(p, r)

    def test_many_paces_and_bankroll_constraints(self):
        for seed, bet in enumerate((25, 25.02, 37.50, 49.98, 50, 75.74)):
            for cash in (0, bet-.01, bet, bet+18.75, 100, 500):
                p = SimParams(bet, round(cash, 2), .54, 50, 250, seed, session_hours=2.25)
                r = simulate(p)
                for spacing in (None, 15, 30, 60):
                    t = stop_timeline(p, r, spacing)
                    self.assertAlmostEqual(t.new_share_all.sum(), r.ruined.mean())
                    self.assertTrue((t.stopped_to_date + t.still_funded == p.sims).all())
                    for row in t.iloc[::12].itertuples():
                        expected = np.sum(r.ruined & (r.ttl_hands*.54 <= row.through_minute + 1e-10))
                        self.assertEqual(row.stopped_to_date, expected)

    def test_workbook_limits_only_optional_sample_paths(self):
        p = SimParams(25, 18.75, 1, 100, 2500, 42, n_trajectories=100)
        r = simulate(p)
        self.assertEqual(excel_path_count(r), 99)
        self.assertEqual(len(session_frame(p, r)), 100)
        self.assertEqual(stop_timeline(p, r).new_stops.sum(), 100)

    def test_no_play_has_no_empirical_rates(self):
        p = SimParams(25, 18.75, .75, 4, 5, 42)
        r = simulate(p)
        stream = io.BytesIO()
        write_excel(p, r, stream)
        book = pd.read_excel(stream, sheet_name=None)
        self.assertTrue(book["Engine_Stats"].Value.iloc[1:17].isna().all())
        self.assertEqual(book["TTL_Distribution"]["count"].iloc[0], 4)
        self.assertEqual(book["Sessions"].ending_cash.sum(), 75)

    def test_two_units_split_or_double_and_one_unit_neither(self):
        # Eight-eight vs 6: after splitting, each 11 would double if funded.
        split_deal = [8, 6, 8, 10, 3, 3, 10, 10, 10]
        for cash, splits, doubles in [(250, 0, 0), (499.99, 0, 0), (500, 1, 0),
                                      (749.99, 1, 0), (750, 1, 1), (1000, 1, 2)]:
            p = SimParams(250, cash, .75, 1, 1, 42)
            r = self.deal(p, split_deal)
            self.assertEqual((r.splits_total, r.das_total), (splits, doubles))
            self.assertEqual(r.doubles_total, doubles)
            self.assertEqual(r.max_exposure_units, 1 + splits + doubles)
            self.assertLessEqual(r.max_exposure_units * p.bet, cash)
        # Double on 11, draw a 2, lose to dealer 17. Both units lost at once.
        p = SimParams(250, 500, .75, 1, 3, 42)
        r = self.deal(p, [5, 10, 6, 7, 2])
        self.assertEqual(r.doubles_total, 1)
        self.assertEqual(r.ttl_hands[0], 1)
        self.assertEqual(r.ending_bankroll[0], 0)
        r = self.deal(p, LOSS + LOSS)
        np.testing.assert_array_equal(r.sample_paths[0], [500, 250, 0, 0])
        self.assertEqual(r.ttl_hands[0], 2)

    def test_changing_dollar_scale_keeps_each_path_in_units(self):
        def run(unit):
            return simulate(SimParams(unit, 5*unit, .75, 1000, 320, 20260424, n_trajectories=1000))
        small, control = run(10), run(25)
        np.testing.assert_array_equal(small.sample_paths / 10, control.sample_paths / 25)
        np.testing.assert_array_equal(small.ruined, control.ruined)
        np.testing.assert_array_equal(small.ttl_hands, control.ttl_hands)
        self.assertTrue((small.ending_bankroll[small.ruined] < 10).all())

    def test_shoe_depletion_and_cut_card(self):
        from bankroll_sim import Shoe
        shoe = Shoe(np.random.default_rng(2026))
        self.assertEqual(len(shoe.cards), 312)
        self.assertEqual(shoe.cards.count(10), 96)
        for rank in range(1, 10):
            self.assertEqual(shoe.cards.count(rank), 24)
        for _ in range(234):
            shoe.draw()
        shoe.ensure_cards()
        self.assertEqual(len(shoe.cards), 78)
        shoe.draw()
        self.assertEqual(len(shoe.cards), 77)
        shoe.ensure_cards()
        self.assertEqual(len(shoe.cards), 312)

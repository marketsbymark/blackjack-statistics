"""Card-level blackjack bankroll Monte Carlo simulator.

Rules modeled: 6-deck shoe, H17, DAS, blackjack pays 3:2, no surrender,
no insurance, flat betting, common Vegas split rules.
"""

from __future__ import annotations

import datetime as _dt
import math
from array import array
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral
from typing import BinaryIO

import numpy as np
import pandas as pd

RULE_SET = (
    "6-deck, H17, DAS, BJ 3:2, no surrender/insurance, "
    "split to 4 hands, split aces one card only"
)
DECKS = 6
RESHUFFLE_AT_CARDS = 78
MAX_SPLIT_HANDS = 4
MAX_ROUND_NET_UNITS = MAX_SPLIT_HANDS * 2.0
DEFAULT_TABLE_MINIMUM = 25.0


def complete_rounds(hours: float, minutes_per_round: float) -> int:
    """Floor the decimal inputs once, without binary division at exact boundaries."""
    if not math.isfinite(hours) or hours < 0:
        raise ValueError("Session length must be finite and nonnegative.")
    if not math.isfinite(minutes_per_round) or minutes_per_round <= 0:
        raise ValueError("Minutes per round must be positive and finite.")
    return int((Decimal(str(hours)) * 60) // Decimal(str(minutes_per_round)))


def wilson_interval(count: int, n: int) -> tuple[float, float]:
    """Two-sided 95% score interval for a proportion of independent sessions."""
    if n <= 0 or not 0 <= count <= n:
        raise ValueError("Expected a positive sample size and a valid event count.")
    z = 1.959963984540054
    p = count / n
    center = (count + z*z/2) / (n + z*z)
    half = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return (0.0 if count == 0 else center-half, 1.0 if count == n else center+half)


@dataclass
class SimParams:
    bet: float
    bankroll: float
    minutes_per_hand: float
    sims: int
    max_hands: int
    seed: int
    sims_per_batch: int = 2000
    n_trajectories: int = 50
    session_hours: float | None = None

    @property
    def table_minimum(self) -> float:
        """One table unit opens every round. Keep the bet field for existing callers."""
        return self.bet

    @property
    def horizon_minutes(self) -> Decimal:
        if self.session_hours is not None:
            return Decimal(str(self.session_hours)) * 60
        return Decimal(str(self.minutes_per_hand)) * int(self.max_hands)

    def checkpoints(self, hours=(1, 2, 4, 8)):
        """Only report clock times within the requested session, including partial rounds."""
        for h in hours:
            if Decimal(str(h)) * 60 <= self.horizon_minutes:
                yield h, complete_rounds(h, self.minutes_per_hand)


    def validate(self) -> None:
        if self.session_hours is not None:
            expected = complete_rounds(self.session_hours, self.minutes_per_hand)
            if expected < 1:
                raise ValueError("Session too short for one round. Increase its length or reduce minutes per round.")
            if self.max_hands != expected:
                raise ValueError("Round limit does not match the requested session length.")
        for name in ("bet", "bankroll", "minutes_per_hand"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.table_minimum <= 0:
            raise ValueError("Table minimum must be positive.")
        if self.bankroll < 0 or self.minutes_per_hand <= 0:
            raise ValueError("bankroll must be nonnegative and minutes_per_hand positive")
        for name in ("bet", "bankroll"):
            cents = Decimal(str(getattr(self, name))) * 100
            if cents != cents.to_integral_value():
                raise ValueError(f"{name} must be in whole cents")
            if name == "bet" and int(cents) % 2:
                raise ValueError("Table minimum must use even cents ($0.02 increments) for exact 3:2 payouts.")
        for name in ("sims", "max_hands", "sims_per_batch", "n_trajectories", "seed"):
            value = getattr(self, name)
            minimum = 1 if name in ("sims", "max_hands", "sims_per_batch") else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass
class SimResult:
    ttl_hands: np.ndarray
    ruined: np.ndarray
    ending_bankroll: np.ndarray
    survival_hands: np.ndarray
    survival_prob: np.ndarray
    sample_paths: np.ndarray
    round_units: np.ndarray
    ev_units: float
    sd_units: float
    avg_exposure_units: float
    max_exposure_units: float
    split_rate: float
    double_rate: float
    das_rate: float
    split_action_rate: float
    double_action_rate: float
    das_action_rate: float
    blackjack_rate: float
    push_rate: float
    player_bust_rate: float
    dealer_bust_rate: float
    multi_bet_rate: float
    hands_played_total: int
    splits_total: int
    doubles_total: int
    das_total: int
    blackjacks_total: int
    pushes_total: int
    player_busts_total: int
    dealer_busts_total: int
    multi_bet_rounds_total: int
    split_rounds_total: int
    double_rounds_total: int
    das_rounds_total: int
    push_rounds_total: int
    player_bust_rounds_total: int


@dataclass
class HandState:
    cards: list[int]
    wager_units: float = 1.0
    from_split: bool = False
    split_aces: bool = False
    doubled: bool = False
    stood: bool = False
    busted: bool = False


@dataclass
class RoundResult:
    net_units: float
    exposure_units: float
    splits: int
    doubles: int
    das: int
    blackjack: int
    pushes: int
    player_busts: int
    dealer_bust: int


class Shoe:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.cards: list[int] = []
        self.shuffle()

    def shuffle(self) -> None:
        one_deck = [1, 2, 3, 4, 5, 6, 7, 8, 9] * 4 + [10] * 16
        cards = one_deck * DECKS
        self.rng.shuffle(cards)
        self.cards = list(cards)

    def ensure_cards(self) -> None:
        if len(self.cards) < RESHUFFLE_AT_CARDS:
            self.shuffle()

    def draw(self) -> int:
        if not self.cards:
            self.shuffle()
        return self.cards.pop()


def hand_value(cards: list[int]) -> tuple[int, bool]:
    total = sum(11 if card == 1 else card for card in cards)
    aces_as_eleven = cards.count(1)
    while total > 21 and aces_as_eleven:
        total -= 10
        aces_as_eleven -= 1
    return total, aces_as_eleven > 0


def is_blackjack(cards: list[int]) -> bool:
    return len(cards) == 2 and hand_value(cards)[0] == 21


def can_split(cards: list[int]) -> bool:
    return len(cards) == 2 and cards[0] == cards[1]


def dealer_should_hit(cards: list[int]) -> bool:
    total, soft = hand_value(cards)
    return total < 17 or (total == 17 and soft)


def _hard_strategy(total: int, dealer_up: int, allow_double: bool) -> str:
    if total >= 17:
        return "stand"
    if 13 <= total <= 16:
        return "stand" if 2 <= dealer_up <= 6 else "hit"
    if total == 12:
        return "stand" if 4 <= dealer_up <= 6 else "hit"
    if total == 11:
        return "double" if allow_double else "hit"
    if total == 10:
        return "double" if allow_double and 2 <= dealer_up <= 9 else "hit"
    if total == 9:
        return "double" if allow_double and 3 <= dealer_up <= 6 else "hit"
    return "hit"


def _soft_strategy(total: int, dealer_up: int, allow_double: bool) -> str:
    if total == 19 and dealer_up == 6 and allow_double:
        return "double"
    if total >= 19:
        return "stand"
    if total == 18:
        if allow_double and 2 <= dealer_up <= 6:
            return "double"
        return "stand" if 2 <= dealer_up <= 8 else "hit"
    if total == 17:
        return "double" if allow_double and 3 <= dealer_up <= 6 else "hit"
    if total in (15, 16):
        return "double" if allow_double and 4 <= dealer_up <= 6 else "hit"
    if total in (13, 14):
        return "double" if allow_double and 5 <= dealer_up <= 6 else "hit"
    return "hit"


def basic_strategy(hand: HandState, dealer_up: int, allow_double: bool, allow_split: bool) -> str:
    total, soft = hand_value(hand.cards)
    if allow_split and can_split(hand.cards):
        pair = hand.cards[0]
        if pair == 1:
            return "split"
        if pair == 10:
            return "stand"
        if pair == 9:
            return "split" if dealer_up in (2, 3, 4, 5, 6, 8, 9) else "stand"
        if pair == 8:
            return "split"
        if pair == 7:
            return "split" if 2 <= dealer_up <= 7 else "hit"
        if pair == 6:
            return "split" if 2 <= dealer_up <= 6 else "hit"
        if pair == 5:
            return _hard_strategy(10, dealer_up, allow_double)
        if pair == 4:
            return "split" if dealer_up in (5, 6) else "hit"
        if pair in (2, 3):
            return "split" if 2 <= dealer_up <= 7 else "hit"
    if soft:
        return _soft_strategy(total, dealer_up, allow_double)
    return _hard_strategy(total, dealer_up, allow_double)


def _fallback_after_declined_split(hand: HandState, dealer_up: int, allow_double: bool) -> str:
    total, soft = hand_value(hand.cards)
    if soft:
        return _soft_strategy(total, dealer_up, allow_double)
    return _hard_strategy(total, dealer_up, allow_double)


def _settle_hand(hand: HandState, dealer_cards: list[int]) -> tuple[float, int, int]:
    player_total, _ = hand_value(hand.cards)
    if player_total > 21:
        return -hand.wager_units, 0, 1

    dealer_total, _ = hand_value(dealer_cards)
    if dealer_total > 21:
        return hand.wager_units, 0, 0
    if player_total > dealer_total:
        return hand.wager_units, 0, 0
    if player_total < dealer_total:
        return -hand.wager_units, 0, 0
    return 0.0, 1, 0


def play_round(shoe: Shoe, bankroll_units: float) -> RoundResult:
    if not math.isfinite(bankroll_units) or bankroll_units < 1.0:
        raise ValueError("A round requires enough bankroll to fund the full base bet")
    shoe.ensure_cards()
    player = [shoe.draw()]
    dealer = [shoe.draw()]
    player.append(shoe.draw())
    dealer.append(shoe.draw())
    dealer_up = dealer[0]

    if is_blackjack(player) or is_blackjack(dealer):
        exposure = 1.0
        if is_blackjack(player) and is_blackjack(dealer):
            return RoundResult(0.0, exposure, 0, 0, 0, 1, 1, 0, 0)
        if is_blackjack(player):
            return RoundResult(1.5, exposure, 0, 0, 0, 1, 0, 0, 0)
        return RoundResult(-1.0, exposure, 0, 0, 0, 0, 0, 0, 0)

    hands = [HandState(player)]
    committed = 1.0
    max_exposure = 1.0
    splits = 0
    doubles = 0
    das = 0
    player_busts = 0
    i = 0

    while i < len(hands):
        hand = hands[i]
        if hand.split_aces:
            total, _ = hand_value(hand.cards)
            hand.busted = total > 21
            player_busts += int(hand.busted)
            hand.stood = True
            i += 1
            continue

        while not hand.stood and not hand.busted:
            total, _ = hand_value(hand.cards)
            if total > 21:
                hand.busted = True
                player_busts += 1
                break

            allow_double = len(hand.cards) == 2
            allow_split = (
                len(hands) < MAX_SPLIT_HANDS
                and can_split(hand.cards)
                and not (hand.cards[0] == 1 and hand.from_split)
            )
            decision = basic_strategy(hand, dealer_up, allow_double, allow_split)

            if decision == "split":
                can_fund = committed + 1.0 <= bankroll_units
                if allow_split and can_fund:
                    first, second = hand.cards
                    split_aces = first == 1
                    hand.cards = [first, shoe.draw()]
                    hand.from_split = True
                    hand.split_aces = split_aces
                    hands.insert(
                        i + 1,
                        HandState([second, shoe.draw()], from_split=True, split_aces=split_aces),
                    )
                    committed += 1.0
                    max_exposure = max(max_exposure, committed)
                    splits += 1
                    if split_aces:
                        hand.stood = True
                        break
                    continue
                decision = _fallback_after_declined_split(hand, dealer_up, allow_double)

            if decision == "double":
                can_fund = committed + hand.wager_units <= bankroll_units
                if allow_double and can_fund:
                    committed += hand.wager_units
                    max_exposure = max(max_exposure, committed)
                    hand.wager_units *= 2.0
                    hand.doubled = True
                    doubles += 1
                    das += int(hand.from_split)
                    hand.cards.append(shoe.draw())
                    total, _ = hand_value(hand.cards)
                    hand.busted = total > 21
                    player_busts += int(hand.busted)
                    hand.stood = True
                    break
                decision = _fallback_after_declined_split(hand, dealer_up, False)

            if decision == "stand":
                hand.stood = True
            elif decision == "hit":
                hand.cards.append(shoe.draw())
            else:
                raise ValueError(f"Unknown strategy decision: {decision}")
        i += 1

    live_hands = [hand for hand in hands if hand_value(hand.cards)[0] <= 21]
    dealer_bust = 0
    if live_hands:
        while dealer_should_hit(dealer):
            dealer.append(shoe.draw())
        dealer_bust = int(hand_value(dealer)[0] > 21)

    net = 0.0
    pushes = 0
    for hand in hands:
        delta, push, bust = _settle_hand(hand, dealer)
        net += delta
        pushes += push

    return RoundResult(
        net_units=net,
        exposure_units=max_exposure,
        splits=splits,
        doubles=doubles,
        das=das,
        blackjack=0,
        pushes=pushes,
        player_busts=player_busts,
        dealer_bust=dealer_bust,
    )


def validate_pmf() -> tuple[float, float]:
    """Compatibility shim for older callers.

    The simulator no longer uses a fixed PMF; EV and SD are measured from the
    simulated card-level rounds.
    """
    raise NotImplementedError("No fixed PMF is used; obtain measured EV/SD from simulate()")


def simulate(params: SimParams) -> SimResult:
    params.validate()
    rng = np.random.default_rng(params.seed)

    ttl_hands = np.empty(params.sims, dtype=np.int64)
    ruined = np.empty(params.sims, dtype=bool)
    ending = np.empty(params.sims, dtype=np.float64)
    # Net outcomes are small half-integers, represented exactly in float32.
    # Sum in float64. Avoid two Python lists of floats for multi-million-round runs.
    round_units_all = array("f")
    bet_cents = int(Decimal(str(params.bet)) * 100)
    start_cents = int(Decimal(str(params.bankroll)) * 100)

    n_samples = min(params.n_trajectories, params.sims)
    sample_paths = np.empty((n_samples, params.max_hands + 1), dtype=np.float64)

    total_exposure = max_exposure = 0.0
    hands_played_total = 0
    splits_total = 0
    doubles_total = 0
    das_total = 0
    blackjacks_total = 0
    pushes_total = 0
    player_busts_total = 0
    dealer_busts_total = 0
    multi_bet_rounds_total = 0
    split_rounds_total = 0
    double_rounds_total = 0
    das_rounds_total = 0
    push_rounds_total = 0
    player_bust_rounds_total = 0

    for sim_idx in range(params.sims):
        shoe = Shoe(rng)
        # Integer cents keep the chosen minimum exact. Never round a balance up
        # to make it eligible and never reduce the flat bet to the balance.
        bankroll_cents = start_cents
        bankroll = bankroll_cents / 100.0
        path = None
        if sim_idx < n_samples:
            path = sample_paths[sim_idx]
            path[0] = bankroll

        ttl = params.max_hands
        is_ruined = False

        for hand_idx in range(1, params.max_hands + 1):
            if bankroll_cents < bet_cents:
                ttl = hand_idx - 1
                is_ruined = True
                if path is not None:
                    path[hand_idx:] = bankroll
                break

            result = play_round(shoe, bankroll_cents / bet_cents)
            bankroll_cents += int(result.net_units * bet_cents)
            bankroll = bankroll_cents / 100.0

            round_units_all.append(result.net_units)
            total_exposure += result.exposure_units
            max_exposure = max(max_exposure, result.exposure_units)
            hands_played_total += 1
            splits_total += result.splits
            doubles_total += result.doubles
            das_total += result.das
            blackjacks_total += result.blackjack
            pushes_total += result.pushes
            player_busts_total += result.player_busts
            dealer_busts_total += result.dealer_bust
            multi_bet_rounds_total += int(result.exposure_units > 1.0)
            split_rounds_total += int(result.splits > 0)
            double_rounds_total += int(result.doubles > 0)
            das_rounds_total += int(result.das > 0)
            push_rounds_total += int(result.pushes > 0)
            player_bust_rounds_total += int(result.player_busts > 0)

            if path is not None:
                path[hand_idx] = bankroll

            if bankroll_cents < bet_cents:
                ttl = hand_idx
                is_ruined = True
                if path is not None and hand_idx < params.max_hands:
                    path[hand_idx + 1 :] = bankroll
                break

        ttl_hands[sim_idx] = ttl
        ruined[sim_idx] = is_ruined
        ending[sim_idx] = bankroll

    # Count stops once, including those at round 0 and on the very last round.
    survival_hands = np.arange(params.max_hands + 1, dtype=np.int64)
    stops = np.bincount(ttl_hands[ruined], minlength=len(survival_hands))
    survival_hits = params.sims - np.cumsum(stops)
    round_units = np.frombuffer(round_units_all, dtype=np.float32)
    ev_units = float(round_units.mean(dtype=np.float64)) if round_units.size else 0.0
    sd_units = float(round_units.std(dtype=np.float64)) if round_units.size else 0.0
    avg_exposure = total_exposure / hands_played_total if hands_played_total else 0.0
    denom = float(hands_played_total) if hands_played_total else 1.0

    result = SimResult(
        ttl_hands=ttl_hands,
        ruined=ruined,
        ending_bankroll=ending,
        survival_hands=survival_hands,
        survival_prob=survival_hits / params.sims,
        sample_paths=sample_paths,
        round_units=round_units,
        ev_units=ev_units,
        sd_units=sd_units,
        avg_exposure_units=avg_exposure,
        max_exposure_units=max_exposure,
        split_rate=split_rounds_total / denom,
        double_rate=double_rounds_total / denom,
        das_rate=das_rounds_total / denom,
        split_action_rate=splits_total / denom,
        double_action_rate=doubles_total / denom,
        das_action_rate=das_total / denom,
        blackjack_rate=blackjacks_total / denom,
        push_rate=push_rounds_total / denom,
        player_bust_rate=player_bust_rounds_total / denom,
        dealer_bust_rate=dealer_busts_total / denom,
        multi_bet_rate=multi_bet_rounds_total / denom,
        hands_played_total=hands_played_total,
        splits_total=splits_total,
        doubles_total=doubles_total,
        das_total=das_total,
        blackjacks_total=blackjacks_total,
        pushes_total=pushes_total,
        player_busts_total=player_busts_total,
        dealer_busts_total=dealer_busts_total,
        multi_bet_rounds_total=multi_bet_rounds_total,
        split_rounds_total=split_rounds_total,
        double_rounds_total=double_rounds_total,
        das_rounds_total=das_rounds_total,
        push_rounds_total=push_rounds_total,
        player_bust_rounds_total=player_bust_rounds_total,
    )
    check_results(params, result)
    return result


def check_results(params: SimParams, result: SimResult) -> None:
    """Fail closed if dollars, rounds, stops or paths don't agree."""
    cents = np.rint(result.ending_bankroll * 100).astype(np.int64)
    start = int(Decimal(str(params.bankroll)) * 100)
    bet = int(Decimal(str(params.bet)) * 100)
    units2 = int(round(result.round_units.sum(dtype=np.float64) * 2))
    if (cents.size != params.sims or np.any(cents < 0)
            or int((cents - start).sum()) != units2 * (bet // 2)):
        raise ArithmeticError("Ending balances do not reconcile to round settlements.")
    if (result.hands_played_total != int(result.ttl_hands.sum())
            or result.hands_played_total != result.round_units.size
            or np.any(result.ttl_hands[~result.ruined] != params.max_hands)
            or np.any(result.ttl_hands > params.max_hands)
            or np.any(result.ttl_hands < 0)):
        raise ArithmeticError("Round counts do not reconcile.")
    if (not np.array_equal(result.ruined, cents < bet)
            or np.any(np.diff(result.survival_prob) > 0)
            or round(result.survival_prob[-1] * params.sims) != int((~result.ruined).sum())
            or not np.array_equal(result.sample_paths[:, -1],
                                  result.ending_bankroll[:len(result.sample_paths)])):
        raise ArithmeticError("Stop counts, survival or sample paths do not reconcile.")


def time_bucket(params: SimParams) -> int:
    """Select a readable default spacing for the first-stop table."""
    for minutes in (1, 5, 10, 15, 30, 60, 120, 240, 480, 720, 1440):
        if params.horizon_minutes <= minutes * 8:
            return minutes
    return 2880


def stop_timeline(params: SimParams, result: SimResult,
                  interval_minutes: int | None = None) -> pd.DataFrame:
    """First stop in (start, end], plus an explicit time-zero bucket.

    Every percentage uses all simulations. None means every completed round.
    Delay converting clock times to floats until exact boundaries are assigned.
    """
    pace = Decimal(str(params.minutes_per_hand))
    horizon = params.horizon_minutes
    if interval_minutes is None:
        limits = np.arange(params.max_hands + 1)
        ends = np.array([float(pace * int(k)) for k in limits])
    else:
        if not isinstance(interval_minutes, Integral) or interval_minutes <= 0:
            raise ValueError("Interval must be a positive integer number of minutes.")
        times = [Decimal(m) for m in range(0, int(math.ceil(horizon)), int(interval_minutes))]
        times.append(horizon)
        limits = np.array([int(t // pace) for t in times])
        ends = np.array([float(t) for t in times])
    counts = np.bincount(result.ttl_hands[result.ruined], minlength=params.max_hands + 1)
    total = counts.cumsum()[limits]
    new = np.diff(total, prepend=0)
    if (int(new.sum()) != int(result.ruined.sum())
            or not np.array_equal(params.sims - total,
                                  np.rint(result.survival_prob[limits] * params.sims))):
        raise ArithmeticError("First stops do not reconcile to ending balances and survival.")
    return pd.DataFrame({
        "through_minute": ends, "through_round": limits,
        "new_stops": new, "new_share_all": new / params.sims,
        "stopped_to_date": total,
        "stopped_share_all": total / params.sims,
        "still_funded": params.sims - total, "sessions": params.sims,
    })


def prompt_float(label: str, default: float) -> float:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return float(default)
    return float(raw)


def prompt_int(label: str, default: int) -> int:
    raw = input(f"{label} [{default}]: ").strip()
    if not raw:
        return int(default)
    return int(raw)


def collect_inputs() -> SimParams:
    print("=" * 60)
    print(" Blackjack Bankroll Monte Carlo")
    print(f" Rules: {RULE_SET}")
    print("=" * 60)
    bet = prompt_float("Table minimum and opening bet ($)", DEFAULT_TABLE_MINIMUM)
    bankroll = prompt_float("Starting bankroll ($)", 500)
    minutes_per_hand = prompt_float("Minutes per hand", 0.5)
    session_hours = prompt_float("Session length (hours)", 4.0)
    sims = prompt_int("Number of simulations", 1000)
    seed = prompt_int("Random seed", 20260424)
    if not math.isfinite(session_hours) or session_hours <= 0:
        raise ValueError("session_hours must be finite and positive")
    if not math.isfinite(minutes_per_hand) or minutes_per_hand <= 0:
        raise ValueError("minutes_per_hand must be finite and positive")
    max_hands = complete_rounds(session_hours, minutes_per_hand)
    params = SimParams(
        bet=bet,
        bankroll=bankroll,
        minutes_per_hand=minutes_per_hand,
        sims=sims,
        max_hands=max_hands,
        session_hours=session_hours,
        seed=seed,
    )
    params.validate()
    return params


def percentile_row(arr: np.ndarray, multiplier: float = 1.0) -> dict:
    return {
        "mean": float(np.mean(arr)) * multiplier,
        "p10": float(np.percentile(arr, 10)) * multiplier,
        "p25": float(np.percentile(arr, 25)) * multiplier,
        "median": float(np.median(arr)) * multiplier,
        "p75": float(np.percentile(arr, 75)) * multiplier,
        "p90": float(np.percentile(arr, 90)) * multiplier,
    }


def print_terminal_report(params: SimParams, result: SimResult) -> None:
    ttl_hands = result.ttl_hands
    ttl_minutes = ttl_hands * params.minutes_per_hand
    ttl_hours = ttl_minutes / 60.0
    ruin_rate = float(result.ruined.mean())

    dollar_loss_per_hand = -result.ev_units * params.bet
    hands_per_hour = 60.0 / params.minutes_per_hand
    ev_dollar_loss_per_hour = dollar_loss_per_hand * hands_per_hour

    print()
    print("-" * 60)
    print(" Inputs")
    print("-" * 60)
    print(f"  Table minimum / bet : ${params.bet:,.2f}")
    print(f"  Starting bankroll   : ${params.bankroll:,.2f}")
    print(f"  Minutes per hand    : {params.minutes_per_hand}")
    print(f"  Simulations         : {params.sims:,}")
    print(f"  Max hands per sim   : {params.max_hands:,}")
    print(f"  Seed                : {params.seed}")
    print(f"  Rule set            : {RULE_SET}")

    print()
    print("-" * 60)
    print(" Engine statistics")
    print("-" * 60)
    print(f"  Rounds played       : {result.hands_played_total:,}")
    if not result.hands_played_total:
        print("  No rounds played. Per-round and hourly estimates are unavailable.")
    else:
        print(f"  E[X] (units)        : {result.ev_units:+.5f}")
        print(f"  SD[X] (units)       : {result.sd_units:.5f}")
        print(f"  Observed loss/base bet: {-result.ev_units * 100:.3f}% (sample estimate)")
        print(f"  Avg exposure        : {result.avg_exposure_units:.3f} units")
        print(f"  Max exposure        : {result.max_exposure_units:.1f} units")
        print(f"  Rounds with split   : {result.split_rate * 100:.2f}%")
        print(f"  Rounds with double  : {result.double_rate * 100:.2f}%")
        print(f"  Rounds with DAS     : {result.das_rate * 100:.2f}%")
        print(f"  Split actions/round : {result.split_action_rate * 100:.2f}%")
        print(f"  Double actions/round: {result.double_action_rate * 100:.2f}%")
        print(f"  Multi-bet rounds    : {result.multi_bet_rate * 100:.2f}%")
        print(f"  EV $ loss per hand  : ${dollar_loss_per_hand:,.4f}")
        print(f"  EV $ loss per hour  : ${ev_dollar_loss_per_hour:,.2f}")

    print()
    print("-" * 60)
    print(" Rounds played, capped at session end (survivors' ruin times unknown)")
    print("-" * 60)
    stats_hands = percentile_row(ttl_hands)
    stats_min = percentile_row(ttl_minutes)
    stats_hr = percentile_row(ttl_hours)
    header = f"  {'stat':<8}{'hands':>12}{'minutes':>14}{'hours':>12}"
    print(header)
    for key in ("mean", "p10", "p25", "median", "p75", "p90"):
        print(
            f"  {key:<8}{stats_hands[key]:>12,.1f}"
            f"{stats_min[key]:>14,.1f}{stats_hr[key]:>12.2f}"
        )

    print()
    print("-" * 60)
    print(" Ruin probability by play duration")
    print("-" * 60)
    for hours, hand_target in params.checkpoints():
        ruined_by = np.mean(result.ruined & (ttl_hands <= hand_target))
        print(
            f"  by {hours:>2}h ({hand_target:>6,} hands) : "
            f"P(ruin) = {ruined_by * 100:5.2f}%"
        )
    print(f"  overall ruin rate (<= {params.max_hands:,} hands): {ruin_rate * 100:.2f}%")
    print(f"  Stop threshold      : below the ${params.table_minimum:,.2f} table minimum")
    print(f"  mean ending bankroll, all players: ${float(result.ending_bankroll.mean()):,.2f}")

    survivors = result.ending_bankroll[~result.ruined]
    if survivors.size:
        print(f"  mean ending bankroll among survivors: ${float(np.mean(survivors)):,.2f}")


def excel_path_count(result: SimResult) -> int:
    return min(len(result.sample_paths), 250_000 // result.sample_paths.shape[1])


def write_excel(params: SimParams, result: SimResult, path: str | BinaryIO) -> None:
    ttl_hands = result.ttl_hands
    ttl_minutes = ttl_hands * params.minutes_per_hand
    ttl_hours = ttl_minutes / 60.0
    hands_per_hour = 60.0 / params.minutes_per_hand

    export_count = excel_path_count(result)
    inputs_df = pd.DataFrame(
        [
            ("Opening bet per round ($)", params.bet),
            ("Table minimum ($)", params.table_minimum),
            ("Gone broke", "Below the table minimum, including zero. Keep all remaining cash."),
            ("Starting bankroll ($)", params.bankroll),
            ("Minutes per hand", params.minutes_per_hand),
            ("Hands per hour", hands_per_hour),
            ("Simulations", params.sims),
            ("Session length (minutes)", float(params.horizon_minutes)),
            ("Max hands per simulation", params.max_hands),
            ("Random seed", params.seed),
            ("Rule set", RULE_SET),
            ("Timing", "First stop only. Start separate, then (start, end]. Shares use all sessions."),
            ("Sample paths exported", export_count),
            ("Generated (UTC)", _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")),
        ],
        columns=["Parameter", "Value"],
    )

    engine_df = pd.DataFrame(
        [
            ("Rounds played", result.hands_played_total),
            ("E[X] (units)", result.ev_units),
            ("SD[X] (units)", result.sd_units),
            ("Observed net / base bet (sample estimate)", result.ev_units),
            ("Average exposure (units)", result.avg_exposure_units),
            ("Max exposure (units)", result.max_exposure_units),
            ("Rounds with split", result.split_rate),
            ("Rounds with double", result.double_rate),
            ("Rounds with DAS", result.das_rate),
            ("Split actions per round", result.split_action_rate),
            ("Double actions per round", result.double_action_rate),
            ("DAS actions per round", result.das_action_rate),
            ("Blackjack rate", result.blackjack_rate),
            ("Push rate", result.push_rate),
            ("Player bust rate", result.player_bust_rate),
            ("Dealer bust rate", result.dealer_bust_rate),
            ("Multi-bet round rate", result.multi_bet_rate),
            ("Total splits", result.splits_total),
            ("Total doubles", result.doubles_total),
            ("Total DAS", result.das_total),
            ("Total rounds with split", result.split_rounds_total),
            ("Total rounds with double", result.double_rounds_total),
            ("Total rounds with DAS", result.das_rounds_total),
        ],
        columns=["Metric", "Value"],
    )

    if not result.hands_played_total:
        # No denominator exists. Totals remain zero, rates and averages are undefined.
        engine_df.loc[1:16, "Value"] = np.nan

    def stats_block(arr: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
        }

    s_hands = stats_block(ttl_hands)
    s_min = stats_block(ttl_minutes)
    s_hr = stats_block(ttl_hours)
    summary_rows = []
    for key in ("mean", "p10", "p25", "median", "p75", "p90"):
        summary_rows.append((f"Session-capped play duration {key} (rounds)", s_hands[key]))
        summary_rows.append((f"Session-capped play duration {key} (minutes)", s_min[key]))
        summary_rows.append((f"Session-capped play duration {key} (hours)", s_hr[key]))
    summary_rows.append(("Gone broke / all sessions", float(result.ruined.mean())))
    summary_rows.append(("Mean ending bankroll (all simulations)", float(np.mean(result.ending_bankroll))))
    summary_rows.append(
        (
            "Mean net result (all simulations)",
            float(np.mean(result.ending_bankroll)) - params.bankroll,
        )
    )
    survivors = result.ending_bankroll[~result.ruined]
    summary_rows.append(
        (
            "Mean ending bankroll (survivors)",
            float(np.mean(survivors)) if survivors.size else float("nan"),
        )
    )
    low, high = wilson_interval(int(result.ruined.sum()), params.sims)
    summary_rows.extend([
        ("Median ending bankroll", float(np.median(result.ending_bankroll))),
        ("Finished ahead", float(np.mean(result.ending_bankroll > params.bankroll))),
        ("Gone broke lower 95% Wilson", low if result.hands_played_total else None),
        ("Gone broke upper 95% Wilson", high if result.hands_played_total else None),
        ("Observed net per active hour ($)", result.ev_units * params.bet * hands_per_hour
         if result.hands_played_total else None),
    ])
    for hours, hand_target in params.checkpoints():
        ruined_by = float(np.mean(result.ruined & (ttl_hands <= hand_target)))
        summary_rows.append((f"P(ruin) by {hours}h", ruined_by))

    # Keep the historical histogram tab with the same right-inclusive convention
    # as the dashboard. Use whole-round edges, never rounded floating bins.
    by_round = stop_timeline(params, result)
    edges = np.unique(np.arange(61, dtype=np.int64) * params.max_hands // 60)
    ends = by_round.through_minute.to_numpy()[edges]
    counts = np.diff(by_round.stopped_to_date.to_numpy()[edges], prepend=0)
    ttl_dist_df = pd.DataFrame({
        "bin_low_minutes": np.insert(ends[:-1], 0, 0.),
        "bin_high_minutes": ends,
        "count": counts,
        "probability": counts / params.sims,
    })

    survival_df = pd.DataFrame(
        {
            "hand_index": result.survival_hands,
            "minutes": result.survival_hands * params.minutes_per_hand,
            "P(bankroll >= table minimum)": result.survival_prob,
        }
    )

    trajectory_columns = {"hand_index": np.arange(result.sample_paths.shape[1])}
    # openpyxl stores cells in memory. Bound only the optional path columns.
    for i in range(export_count):
        trajectory_columns[f"sim_{i + 1}"] = result.sample_paths[i]
    trajectories_df = pd.DataFrame(trajectory_columns)

    summary_rows_extra = [
        ("Gone broke (count below the table minimum)", int(result.ruined.sum())),
        ("Median minutes to first stop (broke sessions only)",
         float(np.median(ttl_minutes[result.ruined])) if result.ruined.any() else None),
    ]
    summary_df = pd.DataFrame(summary_rows + summary_rows_extra, columns=["Metric", "Value"])
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        inputs_df.to_excel(writer, sheet_name="Inputs", index=False)
        engine_df.to_excel(writer, sheet_name="Engine_Stats", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        ttl_dist_df.to_excel(writer, sheet_name="TTL_Distribution", index=False)
        survival_df.to_excel(writer, sheet_name="Survival_Curve", index=False)
        trajectories_df.to_excel(writer, sheet_name="Sample_Trajectories", index=False)
        session_frame(params, result).to_excel(writer, sheet_name="Sessions", index=False)
        stop_timeline(params, result, time_bucket(params)).to_excel(
            writer, sheet_name="Stop_Timeline", index=False)
        by_round.to_excel(writer, sheet_name="Stops_by_Round", index=False)
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                width = max(16, len(str(cell.value)) + 4)
                if sheet.title in {"Inputs", "Summary", "Engine_Stats"}:
                    width = 50 if cell.column == 1 else (90 if sheet.title == "Inputs" else 24)
                sheet.column_dimensions[cell.column_letter].width = width
                if "share_all" in str(cell.value) or str(cell.value).startswith("P(") or cell.value == "probability":
                    for row in sheet.iter_rows(min_row=2, min_col=cell.column, max_col=cell.column):
                        row[0].number_format = "0.00%"


def session_frame(params: SimParams, result: SimResult) -> pd.DataFrame:
    """One auditable row per session, including stopped sessions."""
    return pd.DataFrame({
        "session": np.arange(1, params.sims + 1),
        "rounds": result.ttl_hands,
        "minutes_played": np.round(result.ttl_hands * params.minutes_per_hand, 8),
        "gone_broke": result.ruined,
        "first_stop_round": pd.array(np.where(result.ruined, result.ttl_hands, np.nan), dtype="Int64"),
        "first_stop_minutes": np.where(result.ruined, np.round(result.ttl_hands * params.minutes_per_hand, 8), np.nan),
        "starting_cash": params.bankroll,
        "opening_bet": params.bet,
        "table_minimum": params.table_minimum,
        "ending_cash": result.ending_bankroll,
        "net": (result.ending_bankroll - params.bankroll).round(2),
        "seed": params.seed,
    })


def main() -> None:
    params = collect_inputs()
    print(f"\nRunning {params.sims:,} simulations with card-level engine ...")
    result = simulate(params)
    print_terminal_report(params, result)
    out_path = "bankroll_simulation.xlsx"
    write_excel(params, result, out_path)
    print(f"\nExcel workbook written to: {out_path}")


if __name__ == "__main__":
    main()

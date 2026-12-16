# Changelog

## 2026-12-16 — Bankroll survival and timing

The [dashboard](https://blackjack-statistics.streamlit.app/) now shows how
many sessions went broke, when they stopped and how much cash remained.

### Reading the results

- **Survival** shows the share still able to play after every round. The
  timing table reports new and cumulative stops, their percentages of **all
  sessions**, and the number still funded. Switch between time intervals and
  individual rounds. The median stop time includes only sessions that went broke.
- **Bankroll** shows ending balances and percentiles across all sessions.
  The gold line on the paths chart is the median of the displayed sample.
- **Round stats** separates rounds with an event from the number of times
  it occurred. It also reconciles net settlements to the change in total cash.
  A negative result now displays as a loss.
- Changes to simulation settings take effect only after a successful run.
  The sample path slider updates the chart immediately. Tabs opened on the
  earlier release recover the saved run using its original settings and seed.

### One table minimum

Set the **table minimum** once. It defaults to $25 and sets the exact
opening bet for every round. A player who has exactly that amount can
play. Splits and doubles require enough cash to cover each extra wager.

A session counts as **gone broke** once, the first time the balance falls
below the table minimum. This includes a shortfall at the start or after
the last round. The player keeps the exact balance. The simulator never
rounds cash up or shrinks the opening bet to keep a session going.

For example, starting with $75 at a $37.50 table, a 3:2 blackjack earns
$56.25. Three ordinary losses take the balance from $131.25 to **$18.75**.
The session stops after round four, three minutes in at 45 seconds per
round. The $18.75 remains in the ending balance.

The clock now uses decimal division and rounds down once. A 135-minute
session at 0.54 minutes per round allows 250 rounds. Each interval includes
its end and excludes its start. A stop exactly 30 minutes in belongs to the
first half hour.

### Default run

The default run starts with $500 at a $25 table and uses seed `20260424`.
Four hours at 45 seconds per round allow up to 320 rounds in each of
1,000 sessions.

The visible sidebar slider defaults to 200 paths, or all sessions for a smaller
run. Changing it immediately redraws the Bankroll chart without redealing
cards or changing the reported totals.

| Hour | Newly broke | Share of all | Total broke | Cumulative share | Still funded |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67 | 6.7% | 67 | 6.7% | 933 |
| 2 | 135 | 13.5% | 202 | 20.2% | 798 |
| 3 | 106 | 10.6% | 308 | 30.8% | 692 |
| 4 | 82 | 8.2% | 390 | 39.0% | 610 |

Across 259,358 rounds, the $500,000 starting total fell by $60,800 to
$439,200. The mean ending balance was $439.20 and the median was $387.50.
The 95% Wilson interval of 36.02% to 42.06% measures sampling uncertainty
in the share that went broke under these rules.

### Exports and limits

- Download the selected timing breakdown or individual sessions as CSV.
  Excel adds `Sessions`, `Stop_Timeline` and `Stops_by_Round`. A blank first
  stop means the session remained funded. The Excel histogram uses the same
  interval boundary rule as the dashboard.
- The dashboard allows up to 10,000 sessions, 48 hours, five million possible
  rounds per run and 1,000 displayed paths. Large Excel exports limit sample
  paths to 250,000 balance cells. All sessions still count in the results.
- Checks cover cash, round totals, first stops and survival. Regression tests
  include fractional payouts, exact time boundaries and export reconciliation.

### Small-bankroll stress tests

Each scenario uses the same seed, pace, duration and 1,000 sessions as
the default run. All three can be run directly in the dashboard.

| Starting cash | Table minimum | Gone broke | Share of all |
| ---: | ---: | ---: | ---: |
| $500 | $250 | 948 | 94.8% |
| $50 | $10 | 856 | 85.6% |
| $125 | $25 | 856 | 85.6% |

At the $250 table, an ordinary first-round loss leaves exactly $250 to
play again. A double down or a split commits another $250, putting the
full $500 at risk. Losing the double or both split hands ends the session
in round one.

**43 of 1,000 sessions (4.3%)** went broke in the first round after 35
lost doubles and eight rounds where both split hands lost. Another
217 (21.7%) went broke in round two, bringing the cumulative total to
**260 of 1,000 (26.0%)** after 90 seconds. The median stop among the
948 sessions that went broke was round six.

The $10 and $25 scenarios both started with five full bets. Measured
in units of each table's bet, all 1,000 paths matched round for round.

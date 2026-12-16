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
- Changing inputs leaves the last completed run and downloads in place until
  a new run succeeds.

### Counting a session once

A session has **gone broke** when its balance first falls below the full
flat bet, including zero. Exactly one bet is enough to continue. The player
keeps any unplayable cash. A balance below the bet at the start counts at
time zero, and a stop on the last round counts too. Bets must be at least
$25 in $0.02 increments so a 3:2 payout settles to an exact cent.

For example, a player starting with $75 and betting $37.50 earns $56.25 on a
3:2 blackjack. Three losses take the balance from $131.25 to **$18.75**.
The session stops after round four, three minutes in at 45 seconds per round.

The clock now uses decimal division and rounds down once. A 135-minute
session at 0.54 minutes per round allows 250 rounds. Each interval includes
its end and excludes its start. A stop exactly 30 minutes in belongs to the
first half hour.

### Default run

With $500 starting cash, a $25 flat bet, four hours, 45 seconds per round
and seed `20260424`, the 1,000-session example allowed 320 rounds per session.
The dashboard plots the first 50 paths by default.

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
  rounds per run and 100 displayed paths. Large Excel exports limit sample
  paths to 250,000 balance cells. All sessions still count in the results.
- Checks cover cash, round totals, first stops and survival. Regression tests
  include fractional payouts, exact time boundaries and export reconciliation.

# Blackjack bankroll simulator

[Open the Streamlit dashboard](https://blackjack-statistics.streamlit.app/)

A card-level Monte Carlo model of flat-bet blackjack. The dashboard tracks the
first time a session can no longer cover its next full wager and the balance
that remains. Results include everyone, even if they stop before the first round.

## Using the dashboard

Set starting cash, table minimum, session length, minutes per round and number of
sessions. Run the simulation to replace the current results. A changed input
does not recalculate the report or its downloads until you run again.
Use the visible sidebar slider to change displayed sample paths without
rerunning the simulation. It starts at 200 paths or the number of sessions
if smaller. Summary statistics always include all sessions.

- **Survival** shows end-of-session outcomes and the timing of first stops.
  Select an interval or drill down by round. The CSV also includes zero-event rounds.
- **Bankroll** shows ending percentiles for all sessions, the distribution of
  cash and selected sample paths. The gold line is the median of the displayed
  paths only. A conditional mean for funded sessions is labeled separately.
- **Round stats** reports net returns, exposure, actions, and cash reconciliation.
  The observed net per active hour scales the pooled net per round by the
  assumed pace. It excludes time after a session stopped.
- **Export run data** provides session-level CSV and an on-demand Excel workbook.
  The workbook includes inputs, summary, engine statistics, timing, survival,
  sample paths and individual sessions. Blank stop times mean the session
  remained funded at the end. When there are more than 250,000 path cells,
  the workbook exports fewer sample paths. All sessions and first stops are retained.

## What counts as gone broke?

A session goes broke at the first balance **strictly below the user-set table
minimum**. The minimum is the fixed opening wager and defaults to $25.
Splits and doubles each require one more uncommitted wager. The player can play with
exactly one full bet. Zero and any positive balance below the bet count the same.
Money is retained and no smaller all-in wager is made. All settlements use
integer cents. Even-cent wagers make the 3:2 payout exact to one cent.

For example, a $75 start and $37.50 table minimum produce $131.25 after a natural.
Three full losses leave $18.75. This is one stop after round four. No fifth
wager is placed. At 45 seconds per round the stop is recorded at three minutes.

- Only complete rounds count. Inputs are divided as decimals then floored.
  Splits and doubles happen within a round. The same pace applies to every round.
- A start below the bet counts at time zero. A stop on the final round counts.
  Other intervals exclude their start and include their end. A stop at exactly
  30 minutes belongs in the first half hour. No sessions are double counted.
- Newly broke and cumulative percentages both divide by **all simulations**.
  Cumulative stops plus still-funded sessions must equal the original count.
  The median stop time excludes survivors whose eventual stop times are unknown.
- The Wilson 95% interval measures sampling uncertainty for this model.
  Model assumptions, rules and player behavior can also change outcomes.
  The model makes no claim about a guaranteed hourly loss or theoretical edge.

## Rules

Each new session starts with a fresh six-deck shoe, reshuffled before a round
when fewer than 78 cards remain. The dealer checks for a natural before player
actions and hits soft 17. Blackjack pays 3:2. Simultaneous naturals push.
A split 21 pays even money on a win. Up to four hands, double after split,
one additional card per split ace and no resplitting aces. On a split, both
hands receive a card before play continues on the first. No surrender,
insurance, side bets or counting. The model uses total-dependent H17 basic
strategy, subject to full funding for every additional split and double.

## Local run and verification

Use a Python virtual environment. The test suite includes deterministic
deals, bankroll boundaries, timing, exports and Streamlit AppTest.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

For the terminal and a local workbook, run `python bankroll_sim.py`.
The public dashboard limits requests to 5,000,000 possible rounds, 48 hours
and 1,000 plotted paths. The CLI is available for larger runs. For reproducibility
record the seed, parameters, code revision and installed NumPy version.
The old fixed-outcome VBA model remains retired.

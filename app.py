"""Streamlit interface for the card-level simulator. Only completed runs feed the report."""
from inspect import signature
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from bankroll_sim import (
    SimParams, DEFAULT_TABLE_MINIMUM, complete_rounds, excel_path_count, session_frame, simulate,
    stop_timeline, time_bucket, wilson_interval, write_excel,
)

st.set_page_config(page_title="Blackjack bankroll simulator", page_icon="♠️",
                   layout="wide", initial_sidebar_state="auto")
MINT, CORAL, GOLD, GRAY = "#68dfbe", "#ffa487", "#dfc48e", "#98b1b3"
MAX_ROUNDS = 5_000_000
MAX_PATHS = 1000
DEFAULT = SimParams(DEFAULT_TABLE_MINIMUM, 500., .75, 1000, 320, 20260424, n_trajectories=MAX_PATHS, session_hours=4.)


def stretch(widget):
    # Keep compatibility with installations predating the Streamlit width API.
    return {"width": "stretch"} if "width" in signature(widget).parameters else {"use_container_width": True}


def share_text(count, total):
    return format(count / total, ".2%" if total > 1000 else ".1%")


def html(markup):
    # All interpolated values are local labels or validated numeric values.
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


html("<style>" + Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8") + "</style>")


def money(value, signed=False):
    sign = "−" if value < 0 else "+" if value > 0 and signed else ""
    return f"{sign}${abs(value):,.2f}"


def dollars(value):
    return f"${value:,.0f}" if value == int(value) else money(value)


def clock(minutes):
    """Elapsed hours and minutes, with seconds where needed."""
    hours, rest = divmod(round(minutes * 60, 3), 3600)
    mins, secs = divmod(rest, 60)
    label = f"{int(hours)}:{int(mins):02d}"
    if secs:
        label += ":" + f"{secs:06.3f}".rstrip("0").rstrip(".")
    return label


def title(name, detail):
    html(f'<div class="bj"><div class="section">{name}</div><div class="desc">{detail}</div></div>')


def cards(items):
    parts = ''.join(
        f'<div class="stat"><div class="label">{label}</div><div class="num {color}">{val}</div>'
        f'<small>{note}</small></div>' for label, val, note, color in items
    )
    html(f'<div class="bj kpis">{parts}</div>')


def table(headers, rows, footer=None):
    def row(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    body = "".join(row(cells) for cells in rows)
    foot = "<tfoot>" + row(footer) + "</tfoot>" if footer else ""
    html('<div class="bj"><div class="tablebox" tabindex="0"><table><thead>'
         + row(headers, "th") + "</thead><tbody>" + body + "</tbody>" + foot + "</table></div></div>")


def plot(fig, height=285):
    fig.update_layout(template="none", height=height, margin=dict(t=12, b=12, l=8, r=12),
                      font=dict(family="Arial, sans-serif", size=12, color="#bed0d0"),
                      plot_bgcolor="#0c1719", paper_bgcolor="#0c1719", showlegend=False,
                      hoverlabel=dict(bgcolor="#183336", font_color="#ffffff"), dragmode=False)
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, fixedrange=True, nticks=7)
    fig.update_yaxes(gridcolor="#283a3d", zeroline=False, automargin=True, fixedrange=True, nticks=6)
    st.plotly_chart(fig, theme=None, **stretch(st.plotly_chart),
                    config={"displayModeBar": False, "scrollZoom": False})


@st.cache_data(show_spinner=False, max_entries=1)
def example(params):
    # Only the public default is shared. Custom runs live only in this session.
    return simulate(params)


with st.sidebar:
    html('<div class="bj settings"><span>♠</span>Table settings</div>')
    bankroll = st.number_input("Starting bankroll ($)", 0., 10_000_000., 500., 50., key="cash")
    bet = st.number_input("Table minimum ($)", .02, 1_000_000., DEFAULT_TABLE_MINIMUM, 5., key="unit",
                          help="One table minimum opens each round. Use even cents so 3:2 pays exact cents.")
    hours = st.number_input("Session length (hours)", .25, 48., 4., .25, key="hours")
    pace = st.number_input("Minutes per round", .10, 60., .75, .05, key="pace",
                           help="One round includes all hands from splits. 0.75 minutes = 45 seconds.")
    sims = st.selectbox("Simulated sessions", [100, 500, 1000, 5000, 10000], index=2,
                        format_func=lambda value: f"{value:,}", key="trials")
    path_slot = st.empty()
    with st.expander("Random seed"):
        seed = st.number_input("Seed", 0, 2**32-1, 20260424, key="rng")
    # Suppress binary noise from step buttons without accepting a partial cent.
    pace, hours = round(pace, 10), round(hours, 10)
    rounds = complete_rounds(hours, pace)
    pending = SimParams(round(bet, 10), round(bankroll, 10), pace, sims, rounds, seed,
                        n_trajectories=MAX_PATHS, session_hours=hours)
    units = round(bankroll*100) // max(1, round(bet*100))
    html(f'<div class="bj note">{units:,} full starting bets &nbsp;·&nbsp; {rounds:,} rounds max</div>')
    run = st.button("Run simulation", key="run", type="primary", **stretch(st.button))
    if bankroll < bet:
        st.info("With these settings, all sessions start broke and retain their cash.")
    html('<div class="bj note">Six decks · Blackjack pays 3:2<br>Dealer hits soft 17 · Double after split'
         '<br>One unit per round · No surrender</div>')


def validate_run(p):
    p.validate()
    if p.max_hands * p.sims > MAX_ROUNDS:
        raise ValueError("This run exceeds 5 million possible rounds. Reduce sessions or duration, "
                         "or increase minutes per round.")


state = st.session_state


def restore_session():
    """A Streamlit hot reload can keep the prior module's parameter class alive."""
    previous, result = state.completed
    # Rebind public values to the currently loaded model. A cached instance
    # from a previous build may not have the new table_minimum property.
    params = SimParams(**vars(previous))
    if params.n_trajectories != MAX_PATHS:
        params = replace(params, n_trajectories=MAX_PATHS)
        validate_run(params)
        with st.spinner("Restoring sample paths from the saved seed…"):
            result = example(params) if params == DEFAULT else simulate(params)
        state.pop("book", None)
    state.completed = (params, result)


error = None
try:
    if "completed" in state:
        restore_session()
    validate_run(pending)
    if run or "completed" not in state:
        with st.spinner("Dealing cards and checking balances…"):
            result = example(pending) if pending == DEFAULT else simulate(pending)
        state.completed = (pending, result)
        state.pop("book", None)
except (ValueError, ArithmeticError) as exc:
    error = str(exc)
    st.error(error)
if "completed" not in state:
    st.stop()
p, full = state.completed
# Changing the view selects a prefix of the completed run, with no new card draws.
limit = len(full.sample_paths)
paths = path_slot.slider("Sample paths to display", 10, limit, min(200, limit), 10,
                         key=f"display_paths_{limit}",
                         help="Updates the Bankroll chart immediately, up to 1,000 paths or the number of sessions.")
r = replace(full, sample_paths=full.sample_paths[:paths])
if state.get("book_paths") != paths:
    state.pop("book", None)
if pending != p or error:
    st.info("Inputs changed. Results and downloads still reflect the last completed run.")

n = p.sims
broke = int(r.ruined.sum())
funded = n - broke
cash = r.ending_bankroll
ahead = int((cash > p.bankroll).sum())
even = int(((cash == p.bankroll) & ~r.ruined).sum())
behind = funded - ahead - even
mean_cash = float(cash.mean())
net = round(mean_cash - p.bankroll, 10)
median_cash = float(np.median(cash))
stop_minutes = r.ttl_hands[r.ruined] * p.minutes_per_hand
horizon = float(p.horizon_minutes)
share = broke / n
lo, hi = wilson_interval(broke, n)
stake = dollars(p.table_minimum)
amount = dollars(p.bankroll)
median_stop = clock(float(np.median(stop_minutes))) if broke else "—"
period = f"{p.session_hours:g} hour" + ("" if p.session_hours == 1 else "s")

html(f"""<div class="bj hero"><div class="copy"><div class="kicker">Monte Carlo simulator</div>
<h1>Blackjack bankroll</h1><div class="run">{n:,} sessions <b>·</b> {amount} start <b>·</b>
{stake} table minimum <b>·</b> {period} <b>·</b> {p.max_hands:,} rounds max</div></div>
<div class="cards" aria-hidden="true"><div class="card">A<i>♠</i><strong>♠</strong></div>
<div class="card red">K<i>♦</i><strong>♦</strong></div></div></div>""")

net_color = "gain" if net > 0 else "loss" if net < 0 else ""
cards([
    ("Gone broke", share_text(broke, n), f"{broke:,} of {n:,} sessions", "loss"),
    ("Finished ahead", share_text(ahead, n), f"{ahead:,} of {n:,} sessions", "gain"),
    ("Mean ending balance", money(mean_cash),
     f'<span class="{net_color}">{money(net, True)}</span> vs. start', ""),
    ("Median ending balance", money(median_cash), "All sessions included", ""),
])

overview, outcomes, details = st.tabs(["Survival", "Bankroll", "Round stats"])

with overview:
    left, right = st.columns([1.9, 1], gap="medium")
    with left:
        title("Bankroll survival", f"Share able to open another round at the {stake} table minimum.")
        elapsed = np.round(r.survival_hands * p.minutes_per_hand, 8)
        # Extend the final step across unused time, never past the requested end.
        xs = np.append(elapsed, horizon) if elapsed[-1] < horizon else elapsed
        fractions = np.pad(r.survival_prob, (0, len(xs)-len(elapsed)), mode="edge")
        counts = np.rint(fractions*n).astype(int)
        labels = np.column_stack(([clock(x) for x in xs], counts, n-counts,
                                  np.minimum(np.arange(len(xs)), p.max_hands)))
        fig = go.Figure(go.Scatter(
            x=xs, y=fractions, mode="lines", line=dict(color=MINT, width=2.8, shape="hv", simplify=False),
            fill="tozeroy", fillcolor="rgba(104,223,190,0.105)", customdata=labels,
            hovertemplate="<b>%{customdata[0]} elapsed · round %{customdata[3]}</b><br>"
                          "%{customdata[1]} still funded (%{y:.2%})<br>%{customdata[2]} gone broke<extra></extra>",
        ))
        ticks = np.linspace(0, horizon, 5)
        fig.update_xaxes(range=[0, horizon], tickmode="array", tickvals=ticks, ticktext=[clock(v) for v in ticks])
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%", dtick=.2)
        fig.add_annotation(x=horizon, y=funded/n, xanchor="right", xshift=-4,
                           yshift=21 if funded/n < .8 else -21, text=f"<b>{share_text(funded, n)}</b>",
                           bgcolor="#17443e", borderpad=5, font=dict(color=MINT, size=14), showarrow=False)
        plot(fig, 264)
        ci = (f"95% confidence interval for going broke: {lo:.2%}–{hi:.2%}."
              if r.hands_played_total else "Starting cash was below the table minimum. No cards were dealt.")
        html(f'<div class="bj note">Elapsed time in hours and minutes. {ci}</div>')
    with right:
        groups = [("Gone broke", broke, CORAL), ("Behind, still funded", behind, GOLD),
                  ("Break-even", even, GRAY), ("Ahead", ahead, MINT)]
        bars = "".join(f'<div style="width:{v/n*100}%;background:{c}"></div>' for _, v, c in groups)
        lines = "".join(
            f'<div class="row"><span class="kind"><span class="dot" style="background:{c}"></span>'
            f'{name}</span><span>{v:,}</span><span class="share">{share_text(v, n)}</span></div>'
            for name, v, c in groups
        )
        html(f'<div class="bj outcomes"><div class="section">Session outcomes</div>'
             f'<small>{n:,} sessions at the end of {period}</small><div class="meter">{bars}</div>{lines}'
             f'<div class="detail"><b class="gain">{funded:,} of {n:,}</b> could still cover the {stake} minimum.</div></div>')

    st.divider()
    title("When did sessions go broke?",
          f"Each session counts once, when its balance first falls below the {stake} table minimum. "
          f"All percentages use {n:,} sessions, including those that never went broke.")
    if broke:
        auto = time_bucket(p)
        options = sorted({auto, 15, 30, 60}) + [0]
        selected = st.radio("Breakdown interval", options, index=options.index(auto), horizontal=True,
                            format_func=lambda v: f"{v} min" if v else "By round",
                            label_visibility="collapsed", key=f"interval_{auto}")
        timeline = stop_timeline(p, r, selected or None)
        display = timeline[(timeline.new_stops > 0) | ((timeline.through_minute > 0) & (selected > 0))]
        if not r.hands_played_total:
            display = timeline.iloc[:1]
        most = display.loc[display.new_stops.idxmax()]

        def elapsed_label(row):
            if row.through_round == 0 and row.through_minute == 0:
                return "At start"
            end = clock(row.through_minute)
            if not selected:
                return f"Round {int(row.through_round):,} · {end}"
            return f"{clock(timeline.through_minute.loc[row.Index-1])} – {end}"

        if r.hands_played_total:
            best = next(row for row in display.itertuples() if row.Index == most.name)
            tied = int((display.new_stops == most.new_stops).sum()) > 1
            html(f'<div class="bj note">Median time among the {broke:,} that went broke: '
                 f'<b class="gold">{median_stop}</b>. Peak first stops: <b class="loss">{int(most.new_stops):,}'
                 f' ({most.new_share_all:.2%})</b> at {elapsed_label(best)}'
                 f'{" (first of tied intervals)" if tied else ""}.</div>')
        # Each CSV contains every row. For large ledgers render an interactive grid.
        if len(display) > 120:
            grid = display.copy()
            grid["Elapsed"] = [elapsed_label(x) for x in display.itertuples()]
            grid["New %"] = grid.new_share_all.map("{:.2%}".format)
            grid["Cumulative %"] = grid.stopped_share_all.map("{:.2%}".format)
            st.dataframe(grid.rename(columns={"new_stops": "Newly broke", "stopped_to_date": "Total broke",
                                               "still_funded": "Still funded"})[
                ["Elapsed", "Newly broke", "New %", "Total broke", "Cumulative %", "Still funded"]],
                hide_index=True, **stretch(st.dataframe))
        else:
            rows = [(elapsed_label(x), f"{x.new_stops:,}",
                     f'<div class="bar" style="--fill:{x.new_stops/most.new_stops:.3%}">{x.new_share_all:.2%}</div>',
                     f"{x.stopped_to_date:,}", f"{x.stopped_share_all:.2%}", f"{x.still_funded:,}")
                    for x in display.itertuples()]
            table(["Elapsed time", "Newly broke", "% of all", "Total broke", "Cumulative %", "Still funded"],
                  rows, ["All sessions", f"{broke:,}", f"{share:.2%}", f"{broke:,}", f"{share:.2%}", f"{funded:,}"])
        st.caption(("Only rounds with first stops are shown. The CSV includes every round." if not selected
                    else "Intervals include the end time and exclude the start. A stop at the outset is shown separately.")
                   + " Times are hours:minutes with seconds when needed.")
        st.download_button("Download timing CSV", timeline.to_csv(index=False).encode(),
                           f"blackjack_timing_{p.seed}.csv", "text/csv")
    else:
        st.info(f"0 of {n:,} sessions went broke (0.0%). No first-stop times were observed.")
        st.download_button("Download timing CSV", stop_timeline(p, r).to_csv(index=False).encode(),
                           f"blackjack_timing_{p.seed}.csv", "text/csv")

with outcomes:
    title(f"Sample bankroll paths · {paths:,}", f"First {paths:,} of {n:,} sessions. The gold line is their median. "
          f"Balances stay flat after a stop. The dashed line marks the {stake} minimum.")
    paths_fig = go.Figure()
    point_budget = min(1200, 350_000 // paths)
    step = max(1, int(np.ceil(p.max_hands / point_budget)))
    shown = np.unique(np.append(np.arange(0, p.max_hands+1, step), p.max_hands))
    opacity = min(.38, .24 * (50 / paths)**.65)
    # Bounded trace count. NaN separates paths without a spurious connecting line.
    for group in np.array_split(r.sample_paths, min(paths, 100)):
        y = np.pad(group[:, shown], ((0, 0), (0, 1)), constant_values=np.nan)
        x = np.tile(np.append(shown, np.nan), len(group))
        paths_fig.add_trace(go.Scatter(x=x, y=y.ravel(), mode="lines", hoverinfo="skip",
                                       line=dict(width=1, color=f"rgba(104,223,190,{opacity:.3f})")))
    paths_fig.add_trace(go.Scatter(x=shown, y=np.median(r.sample_paths[:, shown], axis=0),
                                   line=dict(width=2.5, color=GOLD), mode="lines",
                                   hovertemplate="Round %{x}<br>Sample median $%{y:,.2f}<extra></extra>"))
    paths_fig.add_hline(y=p.table_minimum, line_dash="dash", line_color=CORAL)
    paths_fig.update_xaxes(title_text="Round")
    paths_fig.update_yaxes(rangemode="tozero", tickprefix="$", tickformat=",.0f")
    plot(paths_fig, 340)
    if step > 1:
        st.caption(f"Showing every {step} rounds plus the end. Stop counts use every round.")

    q10, q25, q75, q90 = np.percentile(cash, [10, 25, 75, 90])
    cards([(f"{i}th percentile", money(v), "Ending balance", "")
           for i, v in ((10, q10), (25, q25), (75, q75), (90, q90))])
    title("Ending balances", f"All {n:,} sessions, including cash left after a stop.")
    if np.ptp(cash) > 0:
        dist = go.Figure(go.Histogram(x=cash, nbinsx=42, marker_color=MINT,
                                     hovertemplate="%{x}<br>%{y} sessions<extra></extra>"))
        dist.update_layout(bargap=.09)
        dist.add_vline(x=p.bankroll, line_dash="dot", line_color=GOLD,
                       annotation_text="Start", annotation_font_color=GOLD)
        dist.update_xaxes(tickprefix="$", tickformat=",.0f")
        dist.update_yaxes(title_text="Sessions")
        plot(dist)
    else:
        html(f'<div class="bj note">Every session ended at {money(mean_cash)}.</div>')

    conditional = money(float(cash[~r.ruined].mean())) if funded else "N/A"
    html(f'<div class="bj note">Mean ending balance of funded sessions only: {conditional}. '
         f'The dashboard mean of {money(mean_cash)} includes all sessions.</div>')

with details:
    total = r.hands_played_total
    title("Round statistics", f"{total:,} rounds played across {n:,} sessions. A split stays within its initial round.")
    if total:
        hourly = r.ev_units * p.bet * 60 / p.minutes_per_hand
        cards([("Net per base bet", f"{r.ev_units:+.2%}", "Observed return", ""),
               ("Net per active hour", money(hourly, True), "Excludes time after a stop", ""),
               ("Average exposure", f"{r.avg_exposure_units:.2f}×", "In base bets", ""),
               ("Peak exposure", f"{r.max_exposure_units:.0f}×", "In base bets", "")])
        events = [
            ("Split", r.split_rounds_total, r.splits_total),
            ("Double down", r.double_rounds_total, r.doubles_total),
            ("Double after split", r.das_rounds_total, r.das_total),
            ("Blackjack", r.blackjacks_total, r.blackjacks_total),
            ("Push", r.push_rounds_total, r.pushes_total),
            ("Player bust", r.player_bust_rounds_total, r.player_busts_total),
            ("Dealer bust", r.dealer_busts_total, r.dealer_busts_total),
            ("More than one bet risked", r.multi_bet_rounds_total, None),
        ]
        table(["Event", "Rounds", "% of rounds", "Occurrences per 100 rounds"],
              [(name, f"{count:,}", f"{count/total:.2%}", f"{actions*100/total:.2f}" if actions is not None else "—")
               for name, count, actions in events])
        st.caption("Events can overlap. Multiple hands in one round can push, bust, split or double. "
                   "Returns are observed estimates from this run, including bankroll constraints.")
        title("Cash reconciliation", "Net cash from settled rounds must equal the total change in all session balances.")
        delta = int(round(r.round_units.sum(dtype=np.float64)*2)) * (round(p.bet*100)//2)
        table(["Opening cash", "Net settlements", "Ending cash", "Difference"],
              [(money(n*p.bankroll), money(delta/100, True), money(float(cash.sum())),
                money((int(np.rint(cash*100).sum()) - n*round(p.bankroll*100) - delta)/100))])
    else:
        st.info("No rounds played. Returns, exposure and event rates are unavailable.")

st.divider()
with st.expander("Rules and calculation notes"):
    st.write("Each session uses a fresh six-deck shoe and basic strategy. The dealer checks for blackjack "
             "and hits soft 17. A natural pays 3:2. Splitting is allowed up to four hands with doubles "
             "after splitting. Split aces get one card each, cannot be split again and pay even money on 21. "
             "There is no surrender, insurance or counting.")
    html(f'<div class="bj">Each round opens with one table minimum of <b>{stake}</b>. '
         f'A session goes broke at the first balance below <b>{stake}</b>, even at the start '
         f'or after the final round. Exact cents are retained. The bet never shrinks. Additional wagers '
         f'for splits and doubles each require another {stake} of uncommitted cash. If unavailable, '
         f'the hand follows the hit or stand rule. Cards are drawn without replacement until the next '
         f'shuffle, before a round with fewer than 78 cards left.</div>')
    st.write("Only complete rounds count. Timing is measured at settlement, using the same pace for each round. "
             "The 95% Wilson interval measures Monte Carlo sampling uncertainty under these rules. "
             "It does not account for changes in rules or player behavior.")
    st.caption(f"Completed run · {p.minutes_per_hand:g} minutes per round · seed {p.seed} · "
               f"{p.max_hands:,} rounds maximum · {n:,} sessions")
with st.expander("Export run data"):
    st.download_button("Download sessions CSV", session_frame(p, r).to_csv(index=False).encode(),
                       f"blackjack_sessions_{p.seed}.csv", "text/csv")
    st.caption(f"The workbook includes assumptions, results, every session, first stops by round "
               f"and {excel_path_count(r)} sample paths.")
    if st.button("Prepare Excel workbook", key="prepare"):
        with st.spinner("Writing the workbook…"):
            stream = BytesIO()
            write_excel(p, r, stream)
            state.book = stream.getvalue()
            state.book_paths = paths
    if "book" in state:
        st.download_button("Download Excel workbook", state.book, f"blackjack_{p.seed}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

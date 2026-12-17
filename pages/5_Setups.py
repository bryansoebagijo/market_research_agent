"""4H setups: the most-levered coins, read top-down, with the levels a trade would use.

The page deliberately does TWO things in two stages, because CoinGecko's free tier allows
about five requests a minute:

  1. The ranking table, which costs ONE request and loads immediately.
  2. A full top-down read for ONE coin, which runs behind a button.

Scanning all five at once would take minutes and push the rest of the dashboard over the
limit. One coin at a time is both faster to use and kinder to the budget.

The intraday candles come from Binance's public market-data host rather than CoinGecko,
which is what makes true wicks, per-bar volume and a real CVD panel possible at all — see
`setups.analyse_coin`. Only the daily and weekly trend still costs a CoinGecko request, so
the budget above is now mostly spent on the ranking table. A coin with no Binance spot
pair falls back to the old resampled path and the page says so under the chart.
"""

import pandas as pd
import streamlit as st

from agent import setups
from ui_common import (
    cached_open_interest,
    cached_setup,
    money,
    pct,
    md_price,
    position_size,
    price_level,
    setup_grade,
    setup_tv_chart,
)

st.set_page_config(page_title="Setups · Markets Dashboard", page_icon="🎯", layout="wide")
st.title("🎯 4H Setups")
st.caption(
    "The coins carrying the most leverage, read the way a top-down trader reads them: "
    "trend on the weekly and daily, structure and order blocks on the 4H, entry timing "
    "below that. Every level comes off the chart — entry is an order block, the stop is "
    "its far edge, the target is the next structural level — so none of them is a "
    "multiple somebody picked."
)

LONG, SHORT, FLAT = "#2e9e5b", "#d1495b", "#8a8f98"
DIRECTION_COLOUR = {"long": LONG, "short": SHORT, "none": FLAT}
TREND_ICONS = {"bullish": "🟢", "bearish": "🔴", "ranging": "🟡", "unclear": "⚪"}
# Defaults for the position-size box. Both are the trader's own numbers and neither is a
# recommendation: 1% is simply the most common answer to "how much per trade", and the
# page shows what that implies rather than deciding it.
DEFAULT_EQUITY, DEFAULT_RISK_PCT = 1000.0, 1.0

CARD_CSS = """
<style>
.setup-card {
  border: 1px solid rgba(138,143,152,.28); border-radius: 10px;
  padding: .85rem 1.1rem; margin-bottom: .4rem;
  background: rgba(138,143,152,.06);
}
.setup-card .row1 { display:flex; align-items:baseline; gap:.6rem; flex-wrap:wrap; }
.setup-card .sym  { font-size:1.45rem; font-weight:700; letter-spacing:.02em; }
.setup-card .tf   { color:#8a8f98; font-size:.95rem; }
.setup-card .pill { margin-left:auto; border-radius:999px; padding:.2rem .8rem;
                    font-weight:700; font-size:.92rem; letter-spacing:.04em; }
.setup-card .row2 { color:#aeb4bd; font-size:.86rem; margin-top:.35rem; }
.setup-card .row2 b { color:#d7dbe0; font-weight:600; }
</style>
"""

STATUS_NOTES = {
    "active": "price is inside the zone now",
    "fresh": "untested since it formed",
    "tested": "price has been back once and left",
    "distant": "price has moved a long way past it",
}


# ---------------------------------------------------------------- ranking

st.subheader("Where the leverage is")
with st.spinner("Loading open interest…"):
    try:
        rows = cached_open_interest(5)
    except Exception as exc:  # noqa: BLE001
        rows = []
        st.error(f"Couldn't load the derivatives ranking: {exc}")

if not rows:
    st.warning(
        "No ranking came back. CoinGecko's free tier rate-limits aggressively, so this "
        "usually clears on its own."
    )
    st.stop()

st.dataframe(
    pd.DataFrame([
        {
            "Coin": r["symbol"],
            "Open interest": money(r["open_interest"]),
            "24h volume": money(r["volume_24h"]),
            "24h change": pct(r["change_24h"]),
        }
        for r in rows
    ]),
    hide_index=True,
    width="stretch",
)
st.caption(
    "Ranked by open interest summed across every derivatives venue, not by spot volume. "
    "Volume rankings are topped by stablecoins — USDT alone trades more than Bitcoin — "
    "and asking whether to go long or short a dollar peg is not a question. Open interest "
    "is where leveraged directional money actually sits, so it is the right universe for "
    "this page, and it excludes stablecoins without needing a list of them."
)

st.divider()


# ---------------------------------------------------------------- one coin

st.subheader("Read one")
symbols = [r["symbol"] for r in rows]
left, right = st.columns([3, 2])
choice = left.radio("Coin", symbols, horizontal=True, label_visibility="collapsed")
with_15m = right.toggle(
    "Add 15m timing", value=False,
    help="One more request, and only 24 hours of history — enough to time an entry, not "
         "to read structure.",
)

if st.button(f"Analyse {choice}", type="primary"):
    st.session_state["setup_symbol"] = choice
    st.session_state["setup_15m"] = with_15m

target = st.session_state.get("setup_symbol")
if not target:
    st.info(
        "Pick a coin and press Analyse. It needs one CoinGecko call for the daily and "
        "weekly trend — the free tier allows about five a minute — plus two or three to "
        "Binance for the candles, so it runs on demand rather than on page load, then "
        "caches for half an hour."
    )
    st.stop()

with st.spinner(f"Reading {target} across four timeframes…"):
    try:
        data = cached_setup(target, st.session_state.get("setup_15m", False))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Couldn't read {target}: {exc}")
        st.stop()

if not data.get("available"):
    st.warning(f"{target}: {data.get('reason')}")
    cached_setup.clear()
    st.stop()


# ---------------------------------------------------------------- the call

direction = data["direction"]
colour = DIRECTION_COLOUR[direction]
label = {"long": "LONG", "short": "SHORT", "none": "NO SETUP"}[direction]

plan = data["plan"]
exchange = data.get("candle_source") == "binance"

# The header strip: what it is, which way, and how much is behind it — the things worth
# reading before anything else on the page.
bits = [f"Grade <b>{setup_grade(data['conviction'])}</b> "
        f"({data['conviction'] * 100:.0f}% conviction)",
        f"timing <b>{data['timing']}</b>",
        f"ribbon <b>{data['four_hour']['ribbon']}</b>"]
if plan.get("available"):
    blk = plan["block"]
    bits.insert(0, f"<b>{blk['kind'].title()} order block</b> · {blk['status']}")
    bits.insert(1, "entry <b>at market</b>" if plan["entry_basis"] == "market"
                   else "entry <b>at the near edge</b>")
pill = (f"<span class='pill' style='background:{colour}22;color:{colour};"
        f"border:1px solid {colour}66'>{label}"
        + (f" · {plan['rr']:.2f}R" if plan.get("rr") else "") + "</span>")

st.markdown(CARD_CSS + f"""
<div class="setup-card">
  <div class="row1">
    <span class="sym">{data['symbol']}USDT</span>
    <span class="tf">· 4H · {price_level(data['price'])}</span>
    {pill}
  </div>
  <div class="row2">{" · ".join(bits)}</div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"**{data['summary']}**")

if data["counter_trend"]:
    st.warning(
        "This runs against the higher timeframe. Counter-trend trades have to be right "
        "quickly — the senior trend is still pushing the other way."
    )
if data["timing"] == "stretched":
    st.warning(
        "Momentum is already stretched in the trade's direction, which usually means the "
        "trend is right but the price isn't. Waiting for a pullback into the zone is the "
        "point of having a zone."
    )


# ---------------------------------------------------------------- the plan

st.markdown("### The plan")

# The minimum is a rule about which setups are worth taking, so it belongs to the trader
# and not to the module. Changing it rebuilds the plan from the ALREADY CACHED read —
# picking a different one of the levels the chart gave — so it costs no API call and
# answers instantly. It cannot move a price: the levels and the stop are fixed by then.
min_rr = st.slider(
    "Minimum reward : risk", min_value=1.0, max_value=4.0, step=0.25,
    value=float(setups.MIN_REWARD_RISK), key="setup-min-rr",
    help="The target is the nearest level that pays at least this. Nothing is invented — "
         "if no level on the chart pays it, the page says so.",
)
if plan.get("available") and plan.get("min_rr") != min_rr:
    plan = setups.build_plan(direction, plan["block"], data["four_hour"], min_rr=min_rr)

if not plan.get("available"):
    st.info(plan.get("reason", "No plan."))
else:
    note = STATUS_NOTES.get(plan["status"], plan["status"])
    away = plan["block"]["distance_pct"]
    cols = st.columns(4)
    at_market = plan["entry_basis"] == "market"
    cols[0].metric("Entry" if at_market else "Entry zone", price_level(plan["entry"]))
    cols[0].caption(
        f"at market — price is inside the {md_price(plan['entry_low'])}–"
        f"{md_price(plan['entry_high'])} zone"
        if at_market else f"to {price_level(plan['entry_high'])} — {note}")
    cols[1].metric("Stop", price_level(plan["stop"]))
    cols[1].caption(f"{plan['risk_pct']:.1f}% from "
                    + ("the entry" if at_market else "the near edge"))
    if plan["target"]:
        cols[2].metric("Target", price_level(plan["target"]))
        cols[2].caption(f"{plan['reward_pct']:.1f}% — a structural level")
        cols[3].metric("Reward : risk", f"{plan['rr']:.2f}")
        cols[3].caption(f"against a {plan['min_rr']:g}:1 minimum")
        if not plan["meets_min"]:
            st.warning(
                f"**Skip this one.** {plan['below_min_reason']}. The direction may still "
                "be right — the chart just has nowhere to take it that pays your "
                "minimum, and the fix is not a further target but a different setup. "
                "Lower the minimum above if you want to see it anyway."
            )
        elif plan.get("first_level") and plan["first_level"] != plan["target"]:
            st.caption(
                f"Price will likely meet {md_price(plan['first_level'])} first "
                f"({plan['first_level_rr']:.2f}R) — a prior swing level, and a sensible "
                "place to take something off. The target is the next one out that pays "
                f"{plan['min_rr']:g}:1; both are levels the chart already had, and "
                "choosing the further one moved no price and no stop."
            )
    else:
        cols[2].metric("Target", "—")
        cols[2].caption(plan["no_target_reason"])

    st.caption(
        "Price is already in the zone, so the entry is **the market price** — the one you "
        "can actually get. Taking the zone's far edge instead would name a price on the "
        "other side of spot and measure the risk from a fill that hasn't happened."
        if at_market else
        f"Entry is the **near edge** — the side price reaches first on its way in — so "
        f"the reward:risk is the conservative reading rather than one measured from a "
        f"fill in the middle of the zone that may never happen. "
        + (f"The zone sits {abs(away):.1f}% away, so price has to move there first."
           if abs(away) > 0.5 else "")
    )

    if plan["price_in_zone"]:
        st.success("Price is inside the entry zone right now.")
    elif plan["status"] == "distant":
        st.info(
            f"The zone sits {abs(plan['block']['distance_pct']):.0f}% away. This setup has "
            "already played out — it is context for where price came from, not an entry."
        )

    # --- scaling markers, kept firmly second to the structural target -----------
    if plan.get("r_levels"):
        ladder = " · ".join(f"**{s['n']}R** {md_price(s['price'])}"
                            for s in plan["r_levels"])
        st.markdown(f"Scaling markers — {ladder}")
        st.caption(
            "Multiples of the distance to the stop, nothing more: 2R is simply twice "
            "what you are risking. The chart may have no level at any of them, which is "
            "why the reward:risk above is still measured against the structural target "
            "rather than against whichever of these would make the ratio look best."
        )

    # --- what that is worth in units, given the trader's own numbers ------------
    with st.expander("Position size"):
        size_cols = st.columns(2)
        equity = size_cols[0].number_input(
            "Account size (USD)", min_value=0.0, value=DEFAULT_EQUITY, step=100.0,
            key="setup-equity",
        )
        risk_pct = size_cols[1].number_input(
            "Risk per trade (%)", min_value=0.0, max_value=100.0,
            value=DEFAULT_RISK_PCT, step=0.25, key="setup-risk",
        )
        sized = position_size(equity, risk_pct, plan["entry"], plan["stop"])
        if not sized:
            st.caption("Enter an account size and a risk percentage to size this.")
        else:
            out = st.columns(3)
            out[0].metric("Units", f"{sized['qty']:,.4g} {data['symbol']}")
            out[0].caption(f"risk {money(sized['risk_usd'])} if the stop is hit")
            out[1].metric("Notional", money(sized["notional"]))
            out[1].caption("units × entry")
            out[2].metric("Leverage", f"{sized['leverage']:.2f}×")
            out[2].caption("notional ÷ account")
            if sized["leverage"] > 1:
                st.caption(
                    f"The position is {sized['leverage']:.1f}× the account, so it needs "
                    "margin. That is a consequence of a stop this tight, not a "
                    "recommendation — the risk in dollars is still "
                    f"{money(sized['risk_usd'])}, but only while the stop actually fills "
                    "at its price, which in a gap it will not."
                )
            st.caption(
                "Sized so that being stopped out costs exactly the percentage above. "
                "Fees, funding and slippage are not in it."
            )


# ---------------------------------------------------------------- the chart

four = data["four_hour"]

if setup_tv_chart(four, plan, key=f"setup-chart-{data['symbol']}"):
    st.caption(
        "4H candles with **only this trade** drawn on them: its reward and risk as the "
        "green and red bands, the one order block the entry and stop come from, the "
        "level it targets, the nearer level price will meet on the way (dimmed), the "
        "1R/2R/3R scaling markers dashed, and the EMA 13 / 21 / 100 + SMA 50 ribbon. "
        "Entry, stop and target carry their price on the axis. "
        "Every other block and level is context, not this setup, and lives in the panel "
        "below instead. **Drag to pan, scroll to zoom** — the panels move together."
    )
    if exchange:
        st.caption(
            "Real exchange candles: true highs and lows, each bar's own volume along the "
            "bottom, and a **CVD** panel built from genuine order flow — a candle reports "
            "how much of its volume the aggressor bought, so the rest was sold into the "
            "bid, and the difference is the delta. CVD is cumulated from the left edge of "
            "this chart, not from the start of time, so read the slope rather than the "
            "level. It can diverge from price, and when it does that is worth more than "
            "the number itself: price making a new high while CVD does not means the "
            "buying is not behind the move."
        )
    else:
        st.caption(
            f"⚠️ {data['symbol']} has no Binance spot pair, so this falls back to "
            "CoinGecko. Two honest departures from an exchange chart follow. Candles are "
            "resampled from a **close-only** series — a bar's open is the first close "
            "inside it and its wicks reach only as far as the closes did, so real wicks "
            "are longer and every level here needs a *close* beyond it rather than a "
            "touch. And the volume panel is a **line, not bars**, because CoinGecko "
            "reports a rolling 24-hour total rather than each bar's own volume "
            "(measured: BTC's hourly readings sit at ~\\$33B against a ~\\$30B "
            "headline) — drawing that as volume bars would look right and mean something "
            "else entirely. There is no CVD panel either: order flow cannot be inferred "
            "from closes, and a line that guessed from candle direction would look "
            "identical and mean nothing."
        )


# ---------------------------------------------------------------- timeframes

st.markdown("### Timeframes")


def timeframe_row(name: str, trend: str, event, extra: str = "") -> str:
    icon = TREND_ICONS.get(trend, "⚪")
    line = f"**{name}** {icon} {trend}"
    if event:
        line += f" · {event}"
    return line + (f"  \n{extra}" if extra else "")


weekly = data["weekly"]
daily, one_hour, fifteen = data["daily"], data["one_hour"], data["fifteen_min"]
cols = st.columns(4 if fifteen else 3)

with cols[0]:
    st.markdown(timeframe_row(
        "Weekly",
        weekly.get("trend", "unclear") if weekly.get("available") else "unclear",
        weekly.get("event") if weekly.get("available") else None,
    ))
    st.markdown(timeframe_row("Daily", daily["trend"], daily["event"]))
with cols[1]:
    st.markdown(timeframe_row("4H", four["trend"], four["event"]))
    st.caption(
        f"swing threshold {four['threshold_pct']:.2f}%, from this coin's own median 4H "
        f"move of {four['noise_pct']:.2f}%"
    )
with cols[2]:
    st.markdown(timeframe_row("1H", one_hour["trend"], one_hour["event"]))
    st.caption("entry timing only — no vote on direction")
if fifteen:
    with cols[3]:
        st.markdown(timeframe_row("15m", fifteen["trend"], fifteen["event"]))
        st.caption("entry timing only" if exchange else "24h of history only")


# ---------------------------------------------------------------- detail

with st.expander("Levels and order blocks (4H)"):
    a, b = st.columns(2)
    a.markdown("**Resistance above**")
    for level in four["resistance"][:4]:
        a.markdown(f"- {price_level(level['price'])}  ·  {level['distance_pct']:+.1f}%")
    if not four["resistance"]:
        a.caption("none on this timeframe — price is at the top of its range")
    b.markdown("**Support below**")
    for level in four["support"][:4]:
        b.markdown(f"- {price_level(level['price'])}  ·  {level['distance_pct']:+.1f}%")
    if not four["support"]:
        b.caption("none on this timeframe — price is at the bottom of its range")

    st.markdown("**Order blocks**")
    if four["blocks"]:
        st.dataframe(
            pd.DataFrame([
                {
                    "Kind": "sell" if blk["kind"] == "sell" else "buy",
                    "From": price_level(blk["bottom"]),
                    "To": price_level(blk["top"]),
                    "Status": f"{blk['status']} — {STATUS_NOTES.get(blk['status'], '')}",
                    "Impulse": f"{blk['impulse_pct']:+.1f}%",
                    "Age": f"{blk['bars_ago']} bars",
                    "Distance": f"{blk['distance_pct']:+.1f}%",
                }
                for blk in four["blocks"]
            ]),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "A block is the run of opposing bars that an impulsive move left behind — the "
            "last buying before a drop, or the last selling before a rally. It counts as "
            "impulsive when the leg beats "
            f"{setups.IMPULSE_NOISE_MULTIPLE:g}× this coin's own typical bar move, so the "
            "bar scales with the coin rather than being a fixed percentage."
        )
    else:
        st.caption("Nothing impulsive enough to leave a block on this timeframe.")

with st.expander("Momentum"):
    frames = [("Daily", daily), ("4H", four), ("1H", one_hour)]
    if fifteen:
        frames.append(("15m", fifteen))
    st.dataframe(
        pd.DataFrame([
            {
                "Timeframe": name,
                "RSI(14)": f"{read['rsi']:.0f}" if read.get("rsi") is not None else "—",
                "Stoch %K": (f"{read['stoch']['k']:.0f} ({read['stoch']['state']})"
                             if read.get("stoch") else "—"),
                "MACD": (f"{read['macd']['bias']} ({read['macd']['histogram']:+.5f})"
                         if read.get("macd") else "—"),
                "MA ribbon": read.get("ribbon", "—"),
            }
            for name, read in frames
        ]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Stochastic is {setups.STOCH_K},{setups.STOCH_K_SMOOTH},{setups.STOCH_D} and the "
        f"ribbon is EMA{setups.EMA_FAST}/EMA{setups.EMA_SLOW}/EMA{setups.EMA_TREND} with "
        f"SMA{setups.SMA_MID}. **RSI and the Stochastic never choose a side.** In a strong "
        "downtrend RSI sits oversold for weeks, and reading that as a buy is reading the "
        "downtrend itself as a buy signal. They can only argue against entering where the "
        "trend already points — oversold doesn't make a long, it makes a short worth "
        "waiting on."
    )

with st.expander("How that was scored"):
    for factor in data["factors"]:
        mark = "🟢" if factor["points"] > 0 else ("🔴" if factor["points"] < 0 else "⚪")
        st.markdown(f"{mark} **{factor['name']} {factor['points']:+d}** — {factor['detail']}")
    st.caption(
        f"Score {data['score']:+d}. The weekly and daily count double because they set the "
        f"context the 4H move happens inside; a side needs {setups.MIN_DIRECTION_SCORE} "
        "net points before it is called at all."
    )
    if data["brakes"]:
        st.markdown("**Arguing against entering here**")
        for brake in data["brakes"]:
            st.markdown(f"🟠 **{brake['name']}** — {brake['detail']}")

st.divider()
st.caption(
    "**Not a validated edge.** None of this has been backtested, and the reward:risk shown "
    "is arithmetic off two levels, not an expected return. It reads structure that has "
    "already formed and names the levels a setup would use; it does not know what happens "
    "next. Deterministic and rule-based — the same prices always give the same read, with "
    "no model involved. Informational only, not advice."
)

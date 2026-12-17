"""4H setups: the most-levered coins, read top-down, with the levels a trade would use.

The page deliberately does TWO things in two stages, because CoinGecko's free tier allows
about five requests a minute:

  1. The ranking table, which costs ONE request and loads immediately.
  2. A full top-down read for ONE coin, which costs two more and runs behind a button.

Scanning all five at once would cost eleven requests and take minutes, and would push the
rest of the dashboard over the limit. One coin at a time is both faster to use and kinder
to the budget.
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
    price_level,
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
        "Pick a coin and press Analyse. It needs two CoinGecko calls (three with 15m), "
        "and the free tier allows about five a minute, so it runs on demand rather than "
        "on page load — then caches for half an hour."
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

head, meter = st.columns([3, 1])
head.markdown(
    f"## <span style='color:{colour}'>{label}</span> · {data['symbol']} "
    f"<span style='color:#8a8f98;font-size:0.6em'>{price_level(data['price'])}</span>",
    unsafe_allow_html=True,
)
if direction != "none":
    meter.metric("Conviction", f"{data['conviction'] * 100:.0f}%")
    meter.caption(f"timing: {data['timing']}")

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

plan = data["plan"]
st.markdown("### The plan")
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
        cols[2].caption(f"{plan['reward_pct']:.1f}% — next structural level")
        cols[3].metric("Reward : risk", f"{plan['rr']:.2f}")
        cols[3].caption("arithmetic off those levels")
        if plan["rr"] < 1:
            st.warning(
                f"Reward:risk is **{plan['rr']:.2f}** — below 1, so this setup risks more "
                "than the next structural level offers. The direction may still be right; "
                "the levels just don't pay for it here. A target further out would need a "
                "level the chart doesn't currently have."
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


# ---------------------------------------------------------------- the chart

four = data["four_hour"]

if setup_tv_chart(four, plan, key=f"setup-chart-{data['symbol']}"):
    st.caption(
        "4H candles with **only this trade** drawn on them: its reward and risk as the "
        "green and red bands, the one order block the entry and stop come from, the one "
        "level it targets, and the EMA 13 / 21 / 100 + SMA 50 ribbon. Every other block "
        "and level is context, not this setup, and lives in the panel below instead. "
        "**Drag to pan, scroll to zoom** — the two panels move together. "
        "Two honest departures from an exchange chart. Candles are resampled from a "
        "**close-only** series — a bar's open is the first close inside it and its wicks "
        "reach only as far as the closes did, so real wicks are longer and every level "
        "here needs a *close* beyond it rather than a touch. And the volume panel is a "
        "**line, not bars**, because CoinGecko reports a rolling 24-hour total rather "
        "than each bar's own volume (measured: BTC's hourly readings sit at ~\\$33B "
        "against a ~\\$30B headline) — drawing that as volume bars would look right "
        "and mean "
        "something else entirely."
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
        st.caption("24h of history only")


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

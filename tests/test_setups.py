"""
Regression tests for the top-down setup reader in agent/setups.py.

The rules worth pinning are the ones that were got WRONG first time, or that quietly
produce bad trades when they drift:

  * Oscillators must never choose a side. The first version let an oversold RSI vote for
    a long, which scored a chart in a clear downtrend as +6 LONG — reading the downtrend
    itself as a buy signal. This is the single most important rule in the module.
  * The entry timeframe must never vote on direction either. An hour of price action
    arguing with the daily trend is how a plan gets talked out of itself.
  * MACD needs a dead band. On live ARB data the 1H histogram was 0.03% of price —
    indistinguishable from noise — and was casting a directional vote.
  * Volumes must never be summed across resampled buckets: CoinGecko's figure is a
    ROLLING 24-HOUR total, so adding four hourly readings reports four times the volume.
  * The target must be a real structural level or absent. Inventing one (a multiple of
    the stop, say) is exactly what this module exists to avoid.
  * The swing threshold must scale with the instrument and stay inside its clamps.

No network: every test builds its own price path.

Runs under pytest, or directly:  venv\\Scripts\\python.exe tests/test_setups.py
"""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import setups  # noqa: E402


# --- fixtures ------------------------------------------------------------------------

def bars(closes, volume=1_000_000.0):
    """Bars with no wick, which is what resampled close-only data gives."""
    return [{"time": f"t{i:03d}", "close": float(c), "high": float(c), "low": float(c),
             "volume": volume} for i, c in enumerate(closes)]


def sell_block_path():
    """A slow decline, a clean five-bar rally, then an impulsive drop.

    The rally runs 96, 97, 98, 99, 100 so the sell block's edges are known exactly.
    """
    decline = [100 - i * 0.125 for i in range(40)]     # 100.0 down to 95.125
    rally = [96.0, 97.0, 98.0, 99.0, 100.0]
    drop = [90.0, 85.0, 80.0, 78.0, 76.0, 75.0]
    tail = [75.0 + (0.1 if i % 2 else -0.1) for i in range(10)]
    return decline + rally + drop + tail


def read_for(trend, ribbon, rsi=50.0, stoch_state="neutral", label="Daily", macd="flat"):
    """A hand-built timeframe read, for testing the decision rules on their own."""
    return {
        "label": label, "available": True, "price": 100.0, "trend": trend,
        "event": None, "structure": {"available": True, "trend": trend},
        "ribbon": ribbon, "rsi": rsi,
        "stoch": {"k": 10.0 if stoch_state == "oversold" else
                       90.0 if stoch_state == "overbought" else 50.0,
                  "d": 50.0, "state": stoch_state, "bias": "bearish", "rising": False},
        "macd": {"bias": macd, "histogram": 0.0, "crossed": None, "rising": False},
        "blocks": [], "resistance": [], "support": [], "series": [],
        "ma": {}, "threshold_pct": 2.0, "noise_pct": 0.7, "bars": 100,
    }


# --- the rule that matters most ------------------------------------------------------

def test_an_oversold_oscillator_never_creates_a_long():
    """A bearish chart that is deeply oversold must not come out LONG.

    This is the bug the first version shipped with: RSI 14 and %K 2 on a downtrend scored
    +6 LONG, because oversold was allowed to vote for a side instead of only against one.
    """
    daily = read_for("bearish", "bearish", rsi=12.0, stoch_state="oversold")
    four = read_for("bearish", "bearish", rsi=14.0, stoch_state="oversold", label="4H")
    out = setups.decide(daily, four)
    assert out["direction"] != "long", out["direction"]
    assert out["score"] < 0, out["score"]


def test_an_oversold_oscillator_does_brake_a_short():
    """It can't make a long, but it can say this is a poor place to start a short."""
    daily = read_for("bearish", "bearish", rsi=12.0, stoch_state="oversold")
    four = read_for("bearish", "bearish", rsi=14.0, stoch_state="oversold", label="4H")
    out = setups.decide(daily, four)
    assert out["direction"] == "short"
    assert len(out["brakes"]) >= setups.STRETCHED_BRAKE_COUNT
    assert out["timing"] == "stretched"


def test_brakes_only_apply_against_the_chosen_side():
    """An oversold reading is irrelevant to a long; it must not appear as a brake."""
    daily = read_for("bullish", "bullish", rsi=25.0, stoch_state="oversold")
    four = read_for("bullish", "bullish", rsi=25.0, stoch_state="oversold", label="4H")
    out = setups.decide(daily, four)
    assert out["direction"] == "long"
    assert out["brakes"] == []


def test_stretched_timing_cuts_conviction_without_flipping_the_side():
    stretched = setups.decide(
        read_for("bearish", "bearish", rsi=12.0, stoch_state="oversold"),
        read_for("bearish", "bearish", rsi=14.0, stoch_state="oversold", label="4H"))
    clean = setups.decide(
        read_for("bearish", "bearish", rsi=50.0),
        read_for("bearish", "bearish", rsi=50.0, label="4H"))
    assert stretched["direction"] == clean["direction"] == "short"
    assert stretched["conviction"] < clean["conviction"]


def test_the_entry_timeframe_gets_no_vote_on_direction():
    daily = read_for("bearish", "bearish")
    four = read_for("bearish", "bearish", label="4H")
    entry = read_for("bullish", "bullish", label="1H")
    with_entry = setups.decide(daily, four, entry)
    without = setups.decide(daily, four)
    assert with_entry["score"] == without["score"]
    assert with_entry["direction"] == "short"


def test_a_long_against_a_bearish_weekly_is_flagged_counter_trend():
    out = setups.decide(read_for("bullish", "bullish"),
                        read_for("bullish", "bullish", label="4H"),
                        weekly_trend="bearish")
    assert out["direction"] == "long"
    assert out["counter_trend"] is True
    assert "counter-trend" in out["summary"].lower()


def test_the_weekly_is_weighted_like_the_daily():
    neutral = setups.decide(read_for("ranging", "mixed"),
                            read_for("ranging", "mixed", label="4H"))
    weekly = setups.decide(read_for("ranging", "mixed"),
                           read_for("ranging", "mixed", label="4H"),
                           weekly_trend="bearish")
    assert neutral["score"] == 0
    assert weekly["score"] == -2


def test_no_side_without_enough_agreement():
    out = setups.decide(read_for("ranging", "mixed"),
                        read_for("bullish", "mixed", label="4H"))
    assert out["direction"] == "none"
    assert not out["plan"]["available"]


# --- resampling ----------------------------------------------------------------------

def test_resampling_anchors_the_last_bar_on_the_newest_point():
    points = bars(range(1, 12))                 # 11 points into 4-point buckets
    out = setups.resample(points, 4)
    assert len(out) == 2                        # the leading remainder of 3 is dropped
    assert out[-1]["close"] == 11
    assert out[-1]["time"] == points[-1]["time"]


def test_resampling_takes_the_latest_volume_and_never_sums_it():
    """CoinGecko's volume is a rolling 24h total, so summing would quadruple it."""
    points = [{"time": f"t{i}", "close": 100.0, "volume": 1_000.0} for i in range(8)]
    out = setups.resample(points, 4)
    assert all(b["volume"] == 1_000.0 for b in out), [b["volume"] for b in out]


def test_a_resampled_bar_spans_the_closes_inside_it():
    out = setups.resample(bars([10, 30, 20, 25]), 4)
    assert out[0]["high"] == 30 and out[0]["low"] == 10 and out[0]["close"] == 25


# --- the adaptive threshold ----------------------------------------------------------

def test_the_threshold_scales_with_the_instrument():
    calm = [100 * (1.002 if i % 2 else 0.998) ** 1 for i in range(100)]
    wild = [100 * (1.05 if i % 2 else 0.95) ** 1 for i in range(100)]
    assert setups.adaptive_threshold(wild) > setups.adaptive_threshold(calm)


def test_the_threshold_stays_inside_its_clamps():
    flat = [100.0] * 80
    insane = [100 * (3.0 if i % 2 else 0.33) for i in range(80)]
    assert setups.adaptive_threshold(flat) == setups.MIN_SWING_PCT
    assert setups.adaptive_threshold(insane) == setups.MAX_SWING_PCT


def test_the_threshold_is_the_noise_floor_times_the_multiple():
    path = [100 * (1.01 ** i) for i in range(60)]      # a steady 1% per bar
    noise = setups.median_abs_move(path)
    assert abs(noise - 1.0) < 0.01
    assert abs(setups.adaptive_threshold(path) - noise * setups.SWING_NOISE_MULTIPLE) < 0.01


# --- order blocks --------------------------------------------------------------------

def test_a_sell_block_forms_on_the_run_before_an_impulsive_drop():
    path = sell_block_path()
    b = bars(path)
    noise = setups.median_abs_move(path)
    blocks = setups.order_blocks(b, setups.adaptive_threshold(path), noise)
    sells = [x for x in blocks if x["kind"] == "sell"]
    assert sells, blocks
    block = sells[0]
    assert block["top"] == 100.0, block
    assert block["bottom"] == 96.0, block     # the five-bar rally, capped by OB_MAX_RUN
    assert block["impulse_pct"] < 0


def test_a_block_is_dropped_once_price_closes_through_its_far_side():
    path = sell_block_path() + [101.0, 104.0, 108.0]   # reclaimed well above the zone
    b = bars(path)
    noise = setups.median_abs_move(path)
    blocks = setups.order_blocks(b, setups.adaptive_threshold(path), noise)
    assert not any(x["kind"] == "sell" and x["top"] == 100.0 for x in blocks), blocks


def test_a_drift_leaves_no_block():
    """Only an impulsive leg leaves a block; a slow grind does not."""
    path = [100 - i * 0.05 for i in range(120)]
    noise = setups.median_abs_move(path)
    assert setups.order_blocks(bars(path), setups.adaptive_threshold(path), noise) == []


def test_a_block_price_sits_inside_is_active():
    path = sell_block_path() + [97.0]        # back inside the 96-100 zone
    b = bars(path)
    noise = setups.median_abs_move(path)
    blocks = setups.order_blocks(b, setups.adaptive_threshold(path), noise)
    sells = [x for x in blocks if x["kind"] == "sell" and x["top"] == 100.0]
    assert sells and sells[0]["status"] == "active", blocks


def test_pick_block_wants_the_matching_side():
    sell = {"kind": "sell", "status": "fresh", "index": 5}
    buy = {"kind": "buy", "status": "fresh", "index": 9}
    assert setups.pick_block([sell, buy], "short") is sell
    assert setups.pick_block([sell, buy], "long") is buy
    assert setups.pick_block([buy], "short") is None


def test_pick_block_prefers_an_active_zone_over_an_older_fresh_one():
    active = {"kind": "sell", "status": "active", "index": 2}
    fresh = {"kind": "sell", "status": "fresh", "index": 40}
    assert setups.pick_block([fresh, active], "short") is active


# --- the plan ------------------------------------------------------------------------

def pytest_approx(value, tol=1e-9):
    """Local stand-in: this file must run without pytest installed."""
    class _Approx:
        def __eq__(self, other):
            return abs(other - value) <= tol * max(1.0, abs(value))
        def __repr__(self):
            return f"approx({value})"
    return _Approx()


def plan_read(support=(), resistance=()):
    return {
        "price": 100.0,
        "support": [{"price": p, "time": "t", "distance_pct": 0.0} for p in support],
        "resistance": [{"price": p, "time": "t", "distance_pct": 0.0} for p in resistance],
    }


def test_the_target_walks_out_to_the_first_level_that_pays_the_minimum():
    """Not the nearest level — that one paid under 1:1 on nearly every live setup.

    Both prices here are real swing levels. Choosing the further one moves no price and
    no stop; it only decides which of the chart's own levels the trade aims at. 95 pays
    1.98:1 from this entry, just under the 2:1 minimum, so the target is 88.
    """
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    plan = setups.build_plan("short", block, plan_read(support=(95.0, 88.0)))
    assert plan["target"] == 88.0
    assert plan["meets_min"] is True
    assert plan["rr"] >= 2.0
    assert plan["first_level"] == 95.0              # still reported, as the first pause
    assert plan["first_level_rr"] < 2.0
    assert plan["stop"] > block["top"]              # beyond the far edge
    assert plan["entry_low"] == 104.0 and plan["entry_high"] == 108.0


def test_the_target_is_always_one_of_the_chart_s_own_levels():
    """The guardrail on the whole feature: a minimum must never conjure a price.

    Raising the bar may only pick a level further along the list, or run out. It may not
    invent a price that pays, which is precisely how an R-multiple target works and why
    this module does not use one.
    """
    levels = (95.0, 88.0, 70.0)
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    for minimum in (1.0, 2.0, 3.0, 4.0, 8.0):
        plan = setups.build_plan("short", block, plan_read(support=levels),
                                 min_rr=minimum)
        assert plan["target"] in levels


def test_a_chart_with_no_level_that_pays_says_so_instead_of_reaching_further():
    """8:1 is beyond anything here, so the plan reports the best available and fails it."""
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    plan = setups.build_plan("short", block, plan_read(support=(95.0,)), min_rr=8.0)
    assert plan["meets_min"] is False
    assert plan["target"] == 95.0                   # the best the chart offers, unchanged
    assert plan["rr"] < 8.0
    assert "pays 8:1" in plan["below_min_reason"]


def test_raising_the_minimum_never_moves_the_entry_or_the_stop():
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    read = plan_read(support=(95.0, 88.0, 70.0))
    base = setups.build_plan("short", block, read, min_rr=1.0)
    for minimum in (2.0, 3.0, 4.0):
        plan = setups.build_plan("short", block, read, min_rr=minimum)
        assert plan["entry"] == base["entry"]
        assert plan["stop"] == base["stop"]


def test_entry_is_the_near_edge_so_the_reward_risk_is_not_flattered():
    """Price reaches the bottom of a sell zone first, so that is where risk is measured.

    Measuring from the midpoint assumes a fill halfway through the zone that may never
    happen, and it shrinks the stop distance: on live BTC it turned a 4.5:1 setup into a
    7.9:1 one without anything about the chart changing.
    """
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    read = plan_read(support=(95.0,))
    short = setups.build_plan("short", block, read)
    assert short["entry"] == 104.0                  # the near edge, not the 106.0 midpoint
    mid_risk = abs(short["stop"] - block["mid"])
    assert abs(short["stop"] - short["entry"]) > mid_risk

    buy = {"kind": "buy", "bottom": 92.0, "top": 96.0, "mid": 94.0,
           "status": "fresh", "index": 50, "distance_pct": -4.0}
    assert setups.build_plan("long", buy, plan_read(resistance=(105.0,)))["entry"] == 96.0


def test_price_inside_the_zone_enters_at_market_not_at_an_edge_already_passed():
    """The near-edge rule describes an arrival. Once price is in the zone it has arrived.

    Live BTC caught this: price $44,976 inside a $43,685-$45,848 sell block, and the plan
    named $43,685 as the short entry — BELOW spot, so it read as "sell lower than you can
    right now", which is the chasing the zone exists to prevent. It also measured risk
    from a fill that had not happened, reporting 0.37 reward:risk where the same stop and
    target give 1.97 at market.
    """
    read = plan_read(support=(95.0,))                    # price is 100.0
    block = {"kind": "sell", "bottom": 97.0, "top": 104.0, "mid": 100.5,
             "status": "active", "index": 50, "distance_pct": -3.0}
    plan = setups.build_plan("short", block, read)

    assert plan["price_in_zone"] is True
    assert plan["entry_basis"] == "market"
    assert plan["entry"] == 100.0                        # spot, not the 97.0 bottom
    assert plan["entry_low"] == 97.0 and plan["entry_high"] == 104.0   # zone still shown
    # and the arithmetic follows the entry you can actually get: risk is measured from
    # spot to the stop, not from an edge three points the wrong side of it
    assert plan["risk_pct"] == pytest_approx((plan["stop"] - 100.0) / 100.0 * 100)
    assert plan["rr"] > 1.0

    long_block = {"kind": "buy", "bottom": 96.0, "top": 103.0, "mid": 99.5,
                  "status": "active", "index": 50, "distance_pct": -3.0}
    long_plan = setups.build_plan("long", long_block, plan_read(resistance=(110.0,)))
    assert long_plan["entry"] == 100.0                   # not the 103.0 top, above spot


def test_an_entry_outside_the_zone_still_uses_the_near_edge():
    """The market-entry rule must not leak into the normal case it was carved out of."""
    read = plan_read(support=(95.0,))                    # price is 100.0
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    plan = setups.build_plan("short", block, read)
    assert plan["price_in_zone"] is False
    assert plan["entry_basis"] == "near edge"
    assert plan["entry"] == 104.0


def test_a_short_entry_is_never_below_spot_and_a_long_entry_never_above_it():
    """The property the live bug violated, stated directly rather than by example.

    Only over zones order_blocks can actually hand to build_plan. A sell block that has
    fallen entirely below price, or a buy block that has risen entirely above it, is
    `broken` by more than OB_INVALIDATION_BUFFER_PCT and filtered out before a plan is
    ever built — so a sell zone always reaches up to price and a buy zone down to it.
    """
    read = plan_read(support=(80.0,), resistance=(120.0,))        # price is 100.0
    buffer = setups.OB_INVALIDATION_BUFFER_PCT / 100
    sell_zones = [(97.0, 104.0), (99.5, 100.5), (104.0, 108.0), (100.0, 110.0)]
    buy_zones = [(96.0, 103.0), (99.5, 100.5), (92.0, 96.0), (90.0, 100.0)]

    for bottom, top in sell_zones:
        assert not 100.0 > top * (1 + buffer)                     # reachable, not broken
        plan = setups.build_plan("short", {"kind": "sell", "bottom": bottom, "top": top,
                                           "mid": (bottom + top) / 2, "status": "fresh",
                                           "index": 50, "distance_pct": 0.0}, read)
        assert plan["entry"] >= read["price"], (bottom, top, plan["entry"])

    for bottom, top in buy_zones:
        assert not 100.0 < bottom * (1 - buffer)                  # reachable, not broken
        plan = setups.build_plan("long", {"kind": "buy", "bottom": bottom, "top": top,
                                          "mid": (bottom + top) / 2, "status": "fresh",
                                          "index": 50, "distance_pct": 0.0}, read)
        assert plan["entry"] <= read["price"], (bottom, top, plan["entry"])


def test_no_structural_level_means_no_target_rather_than_an_invented_one():
    block = {"kind": "sell", "bottom": 104.0, "top": 108.0, "mid": 106.0,
             "status": "fresh", "index": 50, "distance_pct": 4.0}
    plan = setups.build_plan("short", block, plan_read(support=()))
    assert plan["available"] is True
    assert plan["target"] is None
    assert plan["rr"] is None
    assert "doesn't offer one" in plan["no_target_reason"]


def test_no_block_means_no_plan():
    plan = setups.build_plan("short", None, plan_read(support=(95.0,)))
    assert plan["available"] is False
    assert "order block" in plan["reason"]


def test_a_long_plan_mirrors_a_short_one():
    block = {"kind": "buy", "bottom": 92.0, "top": 96.0, "mid": 94.0,
             "status": "fresh", "index": 50, "distance_pct": -4.0}
    plan = setups.build_plan("long", block, plan_read(resistance=(105.0, 120.0)))
    assert plan["target"] == 105.0
    assert plan["stop"] < block["bottom"]


# --- indicators ----------------------------------------------------------------------

def test_a_near_zero_macd_histogram_reads_flat_not_directional():
    """A perfectly linear ramp drives the histogram to zero; its sign is rounding noise."""
    assert setups.compute_macd([100.0 + i for i in range(80)])["bias"] == "flat"


def test_macd_turns_bullish_on_an_accelerating_rise():
    path = [100 * (1.0 + 0.0004 * i) ** i for i in range(80)]
    assert setups.compute_macd(path)["bias"] == "bullish"


def test_the_stochastic_pins_to_its_bounds():
    rising = [{"close": float(i), "high": float(i), "low": float(i)} for i in range(60)]
    assert setups.compute_stochastic(rising)["k"] == 100.0
    falling = list(reversed(rising))
    assert setups.compute_stochastic(falling)["k"] == 0.0


def test_the_stochastic_survives_a_flat_window():
    flat = [{"close": 100.0, "high": 100.0, "low": 100.0} for _ in range(60)]
    assert setups.compute_stochastic(flat)["k"] == 100.0     # defined, not a ZeroDivision


def test_ema_and_sma_series_line_up_with_their_windows():
    values = [float(i) for i in range(1, 61)]
    assert len(setups.ema_series(values, 10)) == len(values) - 10 + 1
    sma = setups.sma_series(values, 10)
    assert len(sma) == len(values) - 10 + 1
    assert abs(sma[-1] - sum(values[-10:]) / 10) < 1e-9


def test_indicators_return_empty_rather_than_raising_on_short_history():
    assert setups.compute_macd([100.0, 101.0]) == {}
    assert setups.compute_stochastic([{"close": 1.0, "high": 1.0, "low": 1.0}]) == {}
    assert setups.ema_series([1.0], 10) == []


def test_the_ribbon_needs_price_on_the_right_side_of_the_averages():
    up = {"ema_fast": 110.0, "ema_slow": 105.0, "ema_trend": 90.0, "sma_mid": 100.0}
    assert setups.ribbon_bias(115.0, up) == "bullish"
    assert setups.ribbon_bias(85.0, up) == "mixed"      # stacked up, price below: not bullish
    down = {"ema_fast": 90.0, "ema_slow": 95.0, "ema_trend": 110.0, "sma_mid": 100.0}
    assert setups.ribbon_bias(85.0, down) == "bearish"


# --- whole-timeframe read ------------------------------------------------------------

def test_read_timeframe_refuses_rather_than_guessing_on_thin_history():
    out = setups.read_timeframe(bars([100.0] * 12), "4H")
    assert out["available"] is False


def test_read_timeframe_trims_the_charting_series():
    out = setups.read_timeframe(bars([100 + (i % 7) for i in range(400)]), "4H")
    assert out["available"] is True
    assert len(out["series"]) == setups.CHART_BARS


# --- candles and the ribbon ----------------------------------------------------------

def test_a_resampled_candle_has_an_open_that_cannot_escape_its_wick():
    """The open is the bucket's first close, so a body can never poke out of its wick."""
    out = setups.resample(bars([10, 30, 20, 25, 5, 40, 15, 35]), 4)
    assert len(out) == 2
    first = out[0]
    assert first["open"] == 10 and first["close"] == 25
    assert first["low"] == 10 and first["high"] == 30
    for bar in out:
        assert bar["low"] <= bar["open"] <= bar["high"], bar
        assert bar["low"] <= bar["close"] <= bar["high"], bar


def test_every_charting_bar_carries_an_open():
    """The chart draws candles, so a series missing opens would silently render nothing."""
    read = setups.read_timeframe(bars([100 + (i % 11) for i in range(300)]), "4H")
    assert all("open" in b for b in read["series"])


def test_a_bar_without_an_open_gets_one_from_the_previous_close():
    """A period opens where the last one closed. Without this the daily chart is blank."""
    plain = [{"time": "t0", "close": 100.0, "high": 100.0, "low": 100.0},
             {"time": "t1", "close": 110.0, "high": 110.0, "low": 110.0},
             {"time": "t2", "close": 90.0, "high": 90.0, "low": 90.0}]
    out = setups.with_opens(plain)
    assert out[0]["open"] == 100.0           # no predecessor: opens at its own close
    assert out[1]["open"] == 100.0           # the previous close
    assert out[2]["open"] == 110.0
    for bar in out:                          # the body still cannot escape the wick
        assert bar["low"] <= bar["open"] <= bar["high"], bar


def test_with_opens_leaves_a_real_candle_alone():
    candle = {"time": "t", "open": 5.0, "close": 7.0, "high": 9.0, "low": 4.0}
    assert setups.with_opens([candle])[0]["open"] == 5.0


def test_moving_averages_line_up_with_the_bars_they_describe():
    """An EMA(100) series starts 99 bars late; the chart must not have to know that."""
    closes = [float(100 + i) for i in range(300)]
    all_bars = bars(closes)
    shown = setups.with_moving_averages(all_bars[-50:], closes)
    assert len(shown) == 50
    # The last bar's attached values must equal the indicators computed over everything.
    last = shown[-1]
    assert abs(last["ema_fast"] - setups.compute_ema(closes, setups.EMA_FAST)) < 1e-6
    assert abs(last["ema_slow"] - setups.compute_ema(closes, setups.EMA_SLOW)) < 1e-6
    assert abs(last["ema_trend"] - setups.compute_ema(closes, setups.EMA_TREND)) < 1e-6
    assert abs(last["sma_mid"] - sum(closes[-setups.SMA_MID:]) / setups.SMA_MID) < 1e-6


def test_a_slow_average_is_absent_rather_than_wrong_on_short_history():
    """With 60 closes there is no EMA(100); the bar must omit it, not carry a stand-in."""
    closes = [float(100 + i) for i in range(60)]
    shown = setups.with_moving_averages(bars(closes)[-10:], closes)
    assert all("ema_trend" not in b for b in shown)
    assert all("ema_fast" in b for b in shown)


def test_with_moving_averages_does_not_mutate_the_bars_it_was_given():
    closes = [float(100 + i) for i in range(200)]
    source = bars(closes)
    setups.with_moving_averages(source[-20:], closes)
    assert all("ema_fast" not in b for b in source)


# --- exchange candles, order flow and the sizing arithmetic ---------------------------

def fake_kline(open_ms, o, h, l, c, volume, taker_buy, close_ms=None):
    """One row shaped exactly like Binance's, so the parser is tested on the real layout."""
    return [open_ms, f"{o:.8f}", f"{h:.8f}", f"{l:.8f}", f"{c:.8f}", f"{volume:.8f}",
            close_ms if close_ms is not None else open_ms + 14_400_000 - 1,
            "0", 1234, f"{taker_buy:.8f}", "0", "0"]


def klines_from(rows, status=200):
    """Run binance_klines against a canned response, with no socket involved."""
    from agent import market_data

    class Reply:
        status_code = status

        def json(self):
            return rows

    real = market_data.httpx.get
    market_data.httpx.get = lambda *a, **k: Reply()
    try:
        return market_data.binance_klines("BTC", "4h", 10)
    finally:
        market_data.httpx.get = real


def test_delta_is_real_order_flow_not_the_candle_direction():
    """The whole case for the exchange feed: delta is taker-buy minus taker-sell.

    A bar can close UP while more volume was sold into the bid than lifted the offer, and
    that disagreement is the only thing a CVD panel is for. Inferring delta from whether
    the candle closed green would make the two agree by construction and say nothing.
    """
    # Closes up (100 -> 105) but only 30 of 100 units were aggressive buying.
    [bar] = klines_from([fake_kline(0, 100, 106, 99, 105, volume=100.0, taker_buy=30.0)])
    assert bar["close"] > bar["open"]
    assert bar["delta"] == -40.0          # 30 bought - 70 sold
    assert bar["delta"] < 0


def test_a_bar_still_being_traded_is_flagged_as_unfinished():
    import time

    now_ms = int(time.time() * 1000)
    done, live = klines_from([
        fake_kline(now_ms - 28_800_000, 100, 101, 99, 100, 10.0, 5.0,
                   close_ms=now_ms - 14_400_001),
        fake_kline(now_ms - 14_400_000, 100, 101, 99, 100, 10.0, 5.0,
                   close_ms=now_ms + 1_000_000),
    ])
    assert done["closed"] is True
    assert live["closed"] is False


def test_an_unlisted_pair_returns_no_bars_rather_than_raising():
    """Binance answers 400 for a symbol it does not list, and the page must fall back."""
    assert klines_from({"code": -1121, "msg": "Invalid symbol."}, status=400) == []


def test_one_malformed_row_does_not_lose_the_whole_series():
    rows = [fake_kline(0, 100, 101, 99, 100, 10.0, 5.0),
            ["nonsense"],
            fake_kline(14_400_000, 100, 101, 99, 100, 10.0, 5.0)]
    assert len(klines_from(rows)) == 2


def test_bars_are_stamped_with_the_time_they_opened():
    """Exchange convention. Close-stamping would label the live bar 4 hours ahead."""
    [bar] = klines_from([fake_kline(1_700_000_000_000, 100, 101, 99, 100, 10.0, 5.0)])
    assert bar["time"] == "2023-11-14 22:13"


def test_the_r_ladder_runs_away_from_the_stop_in_the_trade_s_direction():
    """2R must be twice the risk BEYOND the entry, on the profitable side, both ways."""
    read = {"price": 100.0, "support": [{"price": 85.0, "time": "x"}],
            "resistance": [{"price": 130.0, "time": "y"}]}
    long_plan = setups.build_plan(
        "long", {"bottom": 98.0, "top": 104.0, "kind": "buy", "status": "active",
                 "distance_pct": 0.0}, read)
    risk = abs(long_plan["entry"] - long_plan["stop"])
    for step in long_plan["r_levels"]:
        assert step["price"] > long_plan["entry"]
        assert step["price"] == pytest_approx(long_plan["entry"] + step["n"] * risk)

    short_plan = setups.build_plan(
        "short", {"bottom": 96.0, "top": 102.0, "kind": "sell", "status": "active",
                  "distance_pct": 0.0}, read)
    risk = abs(short_plan["entry"] - short_plan["stop"])
    for step in short_plan["r_levels"]:
        assert step["price"] < short_plan["entry"]
        assert step["price"] == pytest_approx(short_plan["entry"] - step["n"] * risk)


def test_the_r_ladder_never_replaces_the_structural_target():
    """The reward:risk must stay measured against the level, not against 3R.

    This is the guardrail on the whole feature: an R ladder that fed the headline ratio
    would make every setup read a tidy 1:3 and bury the finding that this one pays 0.6.
    """
    read = {"price": 100.0, "support": [], "resistance": [{"price": 101.0, "time": "y"}]}
    plan = setups.build_plan(
        "long", {"bottom": 98.0, "top": 100.0, "kind": "buy", "status": "active",
                 "distance_pct": 0.0}, read)
    assert plan["target"] == 101.0
    assert plan["rr"] < 1                       # the honest, inconvenient number
    assert plan["r_levels"][-1]["price"] > 101.0   # 3R is further out, and is NOT used


def test_position_size_risks_exactly_what_it_was_told_to():
    from ui_common import position_size

    sized = position_size(equity=10_000.0, risk_pct=1.0, entry=100.0, stop=96.0)
    assert sized["risk_usd"] == pytest_approx(100.0)
    # The point of the whole calculation: units x distance-to-stop == the dollars at risk.
    assert sized["qty"] * 4.0 == pytest_approx(100.0)
    assert sized["notional"] == pytest_approx(2_500.0)
    assert sized["leverage"] == pytest_approx(0.25)


def test_position_size_refuses_a_stop_at_the_entry_instead_of_dividing_by_zero():
    from ui_common import position_size

    assert position_size(10_000.0, 1.0, 100.0, 100.0) is None
    assert position_size(0.0, 1.0, 100.0, 96.0) is None


def test_the_projection_past_the_last_candle_uses_the_median_gap():
    """One missing bar in the feed must not stretch the projection out to nonsense."""
    from ui_common import _tv_future

    times = [0, 3600, 7200, 100_000]        # the last gap is a huge outlier
    forward = _tv_future(times, slots=3)
    assert forward == [103_600, 107_200, 110_800]


def test_a_grade_never_improves_as_conviction_falls():
    from ui_common import setup_grade

    order = ["D", "C", "B", "B+", "A"]
    seen = [setup_grade(c / 100) for c in range(0, 101, 5)]
    assert seen[0] == "D" and seen[-1] == "A"
    assert all(order.index(a) <= order.index(b) for a, b in zip(seen, seen[1:]))


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except AssertionError:
            failures += 1
            frame = traceback.extract_tb(sys.exc_info()[2])[-1]
            print(f"  FAIL  {name}  (line {frame.lineno}: {frame.line})")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  ERROR {name}  {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)

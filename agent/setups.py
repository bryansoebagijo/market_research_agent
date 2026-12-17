"""Top-down intraday setups: higher-timeframe trend, 4H structure, lower-timeframe entry.

The method this implements is the ordinary top-down one:

  1. Read the trend on the SENIOR timeframes (weekly and daily). That decides which
     direction is worth taking at all.
  2. Drop to 4H for the working structure — swings, support and resistance, and the
     ORDER BLOCKS where an impulsive move began.
  3. Confirm with momentum: EMA13/21/100 and SMA50, RSI, Stochastic and MACD.
  4. Drop to 1H (and 15m when asked) to time an entry.

The trade plan is built from LEVELS, not from multiples:

  * Entry  — the order block zone price has to trade back into.
  * Stop   — just beyond the far edge of that zone, because price going there means the
             reason for the trade was wrong.
  * Target — the NEXT STRUCTURAL LEVEL in the trade's direction: the next swing low below
             for a short, the next swing high above for a long.

That matters. A stop at "2 x ATR" and a target at "2:1" are numbers somebody picked; a
stop above the block and a target at the next support are places the chart actually has.
It leaves far less room to quietly fit parameters to recent data.

WHAT IS STILL A JUDGEMENT CALL, stated plainly:

  * How big a move has to be to count as a swing rather than noise.
  * How big a move has to be to count as an "impulse" that leaves an order block behind.

Both are set RELATIVE TO EACH COIN'S OWN typical bar movement rather than as fixed
percentages, so they scale between BTC and a high-beta alt instead of being tuned to one.
The multiples were sanity-checked against the hand-picked thresholds already in
structure.py: on daily bars the same formula returns 4.85% for SOL where a human had
chosen 5.0%, and on 4H it returns about 2.4%, giving roughly one swing every day and a
half. That is a calibration check, NOT a backtest.

NOT A VALIDATED EDGE. Nothing here has been backtested. It reads structure that has
already formed and names the levels a setup would use; it does not know what happens next,
and the risk:reward it prints is arithmetic off those levels, not an expected return.

Two data limits inherited from the free CoinGecko tier:

  * There are no real OHLC candles, only a price series. Bars are built by resampling, so
    a bar's "high" and "low" are the extremes of the closes inside it. Wicks are therefore
    invisible, which makes every level here more conservative than a candle chart: a level
    needs a close beyond it, not a touch.
  * 15m history reaches back only 24 hours, so it is used for entry timing alone and never
    for structure.
"""

import statistics

from agent.structure import analyse, zigzag
from agent.tools import compute_ema, compute_rsi

# ---------------------------------------------------------------- tunables
# All of these are STRUCTURAL choices ("a leg must beat N typical bars"), not values
# fitted to a particular window. See the module docstring.

# A swing must move this many times the coin's own median bar-to-bar change.
SWING_NOISE_MULTIPLE = 3.0
# Guards against a freakishly quiet or wild window producing a nonsense threshold.
MIN_SWING_PCT, MAX_SWING_PCT = 1.0, 8.0

# An "impulse" — the sharp move that leaves an order block behind — must be this many
# times the median bar move. Larger than a swing, because an impulse is the violent kind.
IMPULSE_NOISE_MULTIPLE = 6.0
# At most this many consecutive opposing bars are taken as the block itself.
OB_MAX_RUN = 5
# How many blocks to keep, newest first.
OB_LIMIT = 4
# Price this far beyond a block's far edge counts as having invalidated it.
OB_INVALIDATION_BUFFER_PCT = 0.5
# A block further than this from price is context, not a live setup.
OB_DISTANT_PCT = 12.0

# Momentum. The Stochastic settings match the owner's own chart (5,3,3) rather than the
# textbook 14,3,3 — a faster, noisier version, which is what is actually being read.
STOCH_K, STOCH_K_SMOOTH, STOCH_D = 5, 3, 3
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
# A histogram smaller than this share of price counts as flat rather than as a direction.
# Set from live data: on ARB the 1H histogram was 0.03% of price — indistinguishable from
# noise, yet it was casting a vote on direction. The 4H and daily readings were 0.11% and
# 0.77%, which are real. The band sits between them.
MACD_FLAT_PCT = 0.1
EMA_FAST, EMA_SLOW, EMA_TREND = 13, 21, 100
SMA_MID = 50
RSI_PERIOD = 14

# How much net trend evidence a side needs before it is called at all. Three points is
# one timeframe agreeing with itself twice over, or the daily alone (which counts double).
MIN_DIRECTION_SCORE = 3
# This many stretched-momentum readings means "right trend, wrong price".
STRETCHED_BRAKE_COUNT = 2

# Bars per bucket when resampling the raw series.
HOURS_PER_4H = 4
FIVE_MIN_PER_15M = 3

# How many exchange candles to ask Binance for per timeframe. 400 at 4H is about 66 days,
# which is enough for a 100-period moving average to exist and for the chart to pan back
# well past what it opens on. 1000 is the per-request ceiling.
# Risk multiples drawn beside the structural target, for scaling out.
R_LADDER = (1, 2, 3)

# The least a setup must pay to be worth taking, as reward over risk. The owner's own
# rule. It does NOT bend any number on the chart: it decides which of the levels already
# there is taken as the target, and when to say the chart doesn't offer a trade that pays.
MIN_REWARD_RISK = 2.0

BINANCE_4H_BARS = 400
BINANCE_1H_BARS = 500
BINANCE_15M_BARS = 300
# How many recent bars each timeframe hands back for charting.
CHART_BARS = 160


# ---------------------------------------------------------------- bars

def resample(points: list[dict], per_bucket: int) -> list[dict]:
    """Group raw points into larger bars, anchored so the LAST bar ends on the newest point.

    `points` is {time, close, volume} oldest first. A bar's high and low are the extremes
    of the closes inside it — see the module docstring on why that is conservative.

    Anchoring at the end matters: the newest bar is the one being traded, so it is the one
    that must be whole-numbered. An incomplete bucket at the START is dropped instead.
    """
    if per_bucket <= 1:
        return [dict(p, open=p["close"], high=p["close"], low=p["close"]) for p in points]
    bars: list[dict] = []
    for end in range(len(points), 0, -per_bucket):
        chunk = points[max(0, end - per_bucket):end]
        if len(chunk) < per_bucket:   # leading remainder, not a full bar
            continue
        closes = [p["close"] for p in chunk]
        bars.append({
            "time": chunk[-1]["time"],
            # The bucket's first close stands in for the open, which makes a real candle
            # out of a close-only series. It sits inside the high/low by construction, so
            # the body can never escape the wick — but it is the first close INSIDE the
            # period, not the price the period opened at, so bodies are slightly narrower
            # than on an exchange chart and candles don't butt up against each other.
            "open": closes[0],
            "close": closes[-1],
            "high": max(closes),
            "low": min(closes),
            # CoinGecko's volume figure is a rolling 24h total, not this bar's own volume,
            # so the bucket takes the latest reading rather than summing (summing four
            # hourly readings would report four times the 24h volume).
            "volume": chunk[-1].get("volume"),
        })
    return list(reversed(bars))


def median_abs_move(closes: list[float]) -> float:
    """The coin's own typical bar-to-bar move, as a percentage. The noise floor.

    Median rather than mean, so one gap or rebase doesn't drag the figure upward.
    """
    moves = [abs(closes[i] - closes[i - 1]) / closes[i - 1] * 100
             for i in range(1, len(closes)) if closes[i - 1]]
    return statistics.median(moves) if moves else 0.0


def adaptive_threshold(closes: list[float], multiple: float = SWING_NOISE_MULTIPLE) -> float:
    """A swing threshold scaled to this coin on this timeframe, clamped to sane bounds."""
    noise = median_abs_move(closes)
    return max(MIN_SWING_PCT, min(MAX_SWING_PCT, noise * multiple))


# ---------------------------------------------------------------- indicators

def sma_series(values: list[float], period: int) -> list[float]:
    """Simple moving average at every point it can be computed."""
    if len(values) < period:
        return []
    return [sum(values[i - period + 1:i + 1]) / period
            for i in range(period - 1, len(values))]


def ema_series(values: list[float], period: int) -> list[float]:
    """EMA at every point, seeded with an SMA — the series form of compute_ema.

    MACD needs an EMA *of an EMA*, which a single final value can't give.
    """
    if len(values) < period:
        return []
    k = 2 / (period + 1)
    ema = sum(values[:period]) / period
    out = [ema]
    for v in values[period:]:
        ema = v * k + ema * (1 - k)
        out.append(ema)
    return out


def compute_macd(closes: list[float], fast: int = MACD_FAST, slow: int = MACD_SLOW,
                 signal: int = MACD_SIGNAL) -> dict:
    """MACD line, signal line and histogram, plus which side of the signal it sits on."""
    fast_s, slow_s = ema_series(closes, fast), ema_series(closes, slow)
    if not fast_s or not slow_s:
        return {}
    # The two EMAs start at different offsets; trim the faster one so they line up.
    line = [f - s for f, s in zip(fast_s[slow - fast:], slow_s)]
    sig = ema_series(line, signal)
    if not sig:
        return {}
    hist = [m - s for m, s in zip(line[signal - 1:], sig)]
    if not hist:
        return {}
    crossed = None
    if len(hist) >= 2:
        if hist[-2] <= 0 < hist[-1]:
            crossed = "bullish"
        elif hist[-2] >= 0 > hist[-1]:
            crossed = "bearish"
    # A histogram of -0.0000001 is not "bearish", it is flat. A steady linear trend drives
    # the histogram to zero, so without a dead band the sign is just rounding noise.
    price = abs(closes[-1]) or 1.0
    flat = abs(hist[-1]) < price * MACD_FLAT_PCT / 100
    return {
        "macd": line[-1],
        "signal": sig[-1],
        "histogram": hist[-1],
        "bias": "flat" if flat else ("bullish" if hist[-1] > 0 else "bearish"),
        "crossed": crossed,       # a cross on the most recent bar, if there was one
        "rising": len(hist) >= 2 and hist[-1] > hist[-2],
    }


def compute_stochastic(bars: list[dict], k_period: int = STOCH_K,
                       k_smooth: int = STOCH_K_SMOOTH, d_smooth: int = STOCH_D) -> dict:
    """Smoothed stochastic (%K and %D) over resampled bars."""
    if len(bars) < k_period + k_smooth + d_smooth:
        return {}
    raw = []
    for i in range(k_period - 1, len(bars)):
        window = bars[i - k_period + 1:i + 1]
        hi = max(b["high"] for b in window)
        lo = min(b["low"] for b in window)
        raw.append(100.0 if hi == lo else (bars[i]["close"] - lo) / (hi - lo) * 100)
    k = sma_series(raw, k_smooth)
    d = sma_series(k, d_smooth)
    if not k or not d:
        return {}
    state = "overbought" if k[-1] >= 80 else "oversold" if k[-1] <= 20 else "neutral"
    return {
        "k": k[-1],
        "d": d[-1],
        "state": state,
        "bias": "bullish" if k[-1] > d[-1] else "bearish",
        "rising": len(k) >= 2 and k[-1] > k[-2],
    }


def moving_averages(closes: list[float]) -> dict:
    """The ribbon from the owner's chart: EMA13, EMA21, EMA100 and SMA50."""
    sma50 = sma_series(closes, SMA_MID)
    return {
        "ema_fast": compute_ema(closes, EMA_FAST),
        "ema_slow": compute_ema(closes, EMA_SLOW),
        "ema_trend": compute_ema(closes, EMA_TREND),
        "sma_mid": sma50[-1] if sma50 else None,
    }


def with_opens(bars: list[dict]) -> list[dict]:
    """Make sure every bar has an open, so a candle chart can always be drawn.

    Bars built by `resample` already carry one. Bars assembled by hand from a daily close
    series do not, and a chart given those renders nothing at all rather than complaining
    — a silent blank is the worst failure mode available here. A period opens where the
    last one closed, so the previous close is the right stand-in; the first bar has no
    predecessor and opens at its own close.
    """
    out = []
    for i, bar in enumerate(bars):
        if "open" in bar:
            out.append(bar)
            continue
        opened = bars[i - 1]["close"] if i else bar["close"]
        out.append(dict(bar, open=opened,
                        # Keep the body inside the wick: a gap between one close and the
                        # next would otherwise push the open outside the bar's own range.
                        high=max(bar["high"], opened), low=min(bar["low"], opened)))
    return out


def with_moving_averages(bars: list[dict], closes: list[float]) -> list[dict]:
    """Attach each bar's own moving averages, for charting the ribbon.

    `bars` must be the trailing slice of the series `closes` came from. Doing the
    alignment here means the chart never has to reason about the fact that an EMA(100)
    series starts 99 bars later than the prices it describes.
    """
    out = [dict(b) for b in bars]
    total, shown = len(closes), len(out)
    for name, values, period in (
        ("ema_fast", ema_series(closes, EMA_FAST), EMA_FAST),
        ("ema_slow", ema_series(closes, EMA_SLOW), EMA_SLOW),
        ("ema_trend", ema_series(closes, EMA_TREND), EMA_TREND),
        ("sma_mid", sma_series(closes, SMA_MID), SMA_MID),
    ):
        if not values:
            continue
        for i, bar in enumerate(out):
            # Where this bar sits in `closes`, then where that sits in `values`, which
            # begins at index period-1.
            j = (total - shown + i) - (period - 1)
            if 0 <= j < len(values):
                bar[name] = values[j]
    return out


def ribbon_bias(price: float, mas: dict) -> str:
    """Stacked up, stacked down, or mixed — read off whichever averages are available."""
    fast, slow, trend = mas.get("ema_fast"), mas.get("ema_slow"), mas.get("ema_trend")
    if fast is None or slow is None:
        return "unclear"
    above_trend = None if trend is None else price > trend
    if fast > slow and price > fast and above_trend is not False:
        return "bullish"
    if fast < slow and price < fast and above_trend is not True:
        return "bearish"
    return "mixed"


# ---------------------------------------------------------------- levels

def swing_levels(bars: list[dict], threshold_pct: float) -> dict:
    """Support and resistance, taken from the zigzag's own confirmed pivots.

    Resistance is every swing HIGH above price; support every swing LOW below it. Levels
    nobody is near are useless, so each list is returned nearest-first.
    """
    closes = [b["close"] for b in bars]
    if not closes:
        return {"resistance": [], "support": [], "pivots": []}
    pivots = zigzag(closes, threshold_pct)
    price = closes[-1]
    resistance, support = [], []
    for p in pivots:
        level = {"price": p["value"], "index": p["index"],
                 "time": bars[p["index"]].get("time"),
                 "distance_pct": (p["value"] - price) / price * 100 if price else 0.0}
        if p["kind"] == "high" and p["value"] > price:
            resistance.append(level)
        elif p["kind"] == "low" and p["value"] < price:
            support.append(level)
    resistance.sort(key=lambda l: l["price"])            # nearest above first
    support.sort(key=lambda l: l["price"], reverse=True)  # nearest below first
    return {"resistance": resistance, "support": support, "pivots": pivots}


def order_blocks(bars: list[dict], threshold_pct: float, noise_pct: float,
                 limit: int = OB_LIMIT) -> list[dict]:
    """Zones where an impulsive move began — the last opposing bars before the break.

    A SELL block is the run of up-closing bars that ends at a swing high which an
    impulsive drop then left. A BUY block is the mirror. The zone spans that run's full
    range, which is wider than a single candle's body and matches how the zones are
    actually drawn by hand.

    Each block is scored for whether it is still worth anything:

      fresh        price has not come back to it since it formed
      active       price is inside it RIGHT NOW — the trigger
      tested       price returned, touched it and left
      invalidated  price closed through the far side; the reason is gone
      distant      still technically valid, but price is far away and has moved on
    """
    closes = [b["close"] for b in bars]
    if len(closes) < 10:
        return []
    # One pivot is enough: the leg that left it runs to the latest bar, which is exactly
    # the case where a block formed by a move still in progress matters most.
    pivots = zigzag(closes, threshold_pct)
    if not pivots:
        return []

    impulse_pct = noise_pct * IMPULSE_NOISE_MULTIPLE
    price = closes[-1]
    blocks: list[dict] = []

    for n, piv in enumerate(pivots):
        # The leg that left this pivot. The final pivot's leg runs to the latest bar,
        # which is how a block formed by a move still in progress gets picked up.
        if n + 1 < len(pivots):
            end_index, end_value = pivots[n + 1]["index"], pivots[n + 1]["value"]
        else:
            end_index, end_value = len(bars) - 1, price
        if not piv["value"] or end_index <= piv["index"]:
            continue
        leg_pct = (end_value - piv["value"]) / piv["value"] * 100
        if abs(leg_pct) < impulse_pct:
            continue                      # a drift, not an impulse: leaves no block

        selling = piv["kind"] == "high"   # a high that an impulsive drop left behind

        # Walk back from the pivot collecting the opposing run that preceded the move.
        start = piv["index"]
        while (start > 0 and piv["index"] - start < OB_MAX_RUN - 1
               and ((selling and closes[start] > closes[start - 1])
                    or (not selling and closes[start] < closes[start - 1]))):
            start -= 1
        run = bars[start:piv["index"] + 1]
        if not run:
            continue
        top = max(b["high"] for b in run)
        bottom = min(b["low"] for b in run)
        if top <= bottom:
            continue

        # Did price come back into the zone after the block formed?
        after = bars[piv["index"] + 1:]
        returned = any(b["high"] >= bottom and b["low"] <= top for b in after)

        buffer = OB_INVALIDATION_BUFFER_PCT / 100
        if selling:
            broken = price > top * (1 + buffer)
            gap_pct = (bottom - price) / price * 100 if price else 0.0
        else:
            broken = price < bottom * (1 - buffer)
            gap_pct = (price - top) / price * 100 if price else 0.0

        if broken:
            status = "invalidated"
        elif bottom <= price <= top:
            status = "active"
        elif abs(gap_pct) > OB_DISTANT_PCT:
            status = "distant"
        elif returned:
            status = "tested"
        else:
            status = "fresh"

        blocks.append({
            "kind": "sell" if selling else "buy",
            "top": top,
            "bottom": bottom,
            "mid": (top + bottom) / 2,
            "index": piv["index"],
            "time": bars[piv["index"]].get("time"),
            "bars_ago": len(bars) - 1 - piv["index"],
            "impulse_pct": leg_pct,
            "status": status,
            # How far price sits from the near edge; negative means price is the other side.
            "distance_pct": gap_pct,
        })

    blocks.sort(key=lambda b: b["index"], reverse=True)   # newest first
    return [b for b in blocks if b["status"] != "invalidated"][:limit]


# ---------------------------------------------------------------- one timeframe

def read_timeframe(bars: list[dict], label: str, multiple: float = SWING_NOISE_MULTIPLE) -> dict:
    """Everything one timeframe has to say: structure, levels, blocks and momentum."""
    closes = [b["close"] for b in bars]
    if len(closes) < 30:
        return {"label": label, "available": False, "reason": "not enough bars"}

    noise = median_abs_move(closes)
    threshold = adaptive_threshold(closes, multiple)
    # structure.analyse wants {date, close}; the bar's time stands in for the date.
    series = [{"date": b.get("time", ""), "close": b["close"]} for b in bars]
    structure = analyse(series, threshold)
    levels = swing_levels(bars, threshold)
    mas = moving_averages(closes)
    price = closes[-1]

    return {
        "label": label,
        "available": True,
        "price": price,
        "bars": len(bars),
        # The recent bars, for charting, each carrying its own moving averages. Trimmed
        # because a 721-point 1H series makes a chart no one can read and a payload
        # Streamlit has to hash on every rerun.
        "series": with_moving_averages(with_opens(bars[-CHART_BARS:]), closes),
        "noise_pct": noise,
        "threshold_pct": threshold,
        "structure": structure,
        "trend": structure.get("trend", "unclear") if structure.get("available") else "unclear",
        "event": structure.get("event") if structure.get("available") else None,
        "resistance": levels["resistance"],
        "support": levels["support"],
        "blocks": order_blocks(bars, threshold, noise),
        "ma": mas,
        "ribbon": ribbon_bias(price, mas),
        "rsi": compute_rsi(closes, RSI_PERIOD),
        "stoch": compute_stochastic(bars),
        "macd": compute_macd(closes),
    }


# ---------------------------------------------------------------- the call

def _trend_factors(read: dict) -> list[dict]:
    """What gives a DIRECTION: structure, its last event, the MA ribbon, and MACD.

    Oscillators are deliberately absent. See `_brake_factors` for why.
    """
    if not read.get("available"):
        return []
    out = []

    trend = read.get("trend")
    if trend in ("bullish", "bearish"):
        out.append({"name": f"{read['label']} structure",
                    "points": 1 if trend == "bullish" else -1,
                    "detail": f"swings are {trend}"})

    event = read.get("event")
    if event and read.get("structure", {}).get("event_note"):
        # BOS continues the trend it happened in; CHoCH warns against it.
        direction = 1 if trend == "bullish" else -1
        points = direction if event == "BOS" else -direction if event == "CHoCH" else 0
        if event == "breakout":
            points = 1
        elif event == "breakdown":
            points = -1
        if points:
            out.append({"name": f"{read['label']} {event}", "points": points,
                        "detail": read["structure"]["event_note"]})

    ribbon = read.get("ribbon")
    if ribbon in ("bullish", "bearish"):
        out.append({"name": f"{read['label']} moving averages",
                    "points": 1 if ribbon == "bullish" else -1,
                    "detail": f"EMA{EMA_FAST}/EMA{EMA_SLOW}/EMA{EMA_TREND} stacked {ribbon}"})

    macd = read.get("macd") or {}
    if macd.get("bias") in ("bullish", "bearish"):
        out.append({"name": f"{read['label']} MACD",
                    "points": 1 if macd["bias"] == "bullish" else -1,
                    "detail": f"histogram {macd['histogram']:+.4g}"
                              + (f", {macd['crossed']} cross on the last bar"
                                 if macd.get("crossed") else "")})

    return out


def _brake_factors(read: dict, direction: str) -> list[dict]:
    """Where momentum is already stretched AGAINST taking the trade here.

    RSI and the Stochastic are brakes, never a direction. This is the single most
    important rule in this module, and getting it wrong is the classic way a trend
    follower turns into a knife catcher: in a strong downtrend RSI sits oversold for
    weeks, and reading that as "buy" is reading the downtrend itself as a buy signal.

    So an extreme reading can only argue against entering in the direction the TREND has
    already chosen — it never votes for the other side. Oversold does not make a long; it
    makes a short worth waiting on.
    """
    if not read.get("available") or direction not in ("long", "short"):
        return []
    out = []
    short = direction == "short"

    rsi = read.get("rsi")
    if rsi is not None:
        if short and rsi <= 30:
            out.append({"name": f"{read['label']} RSI",
                        "detail": f"RSI {rsi:.0f} — already oversold, so this is a poor "
                                  "place to start a short"})
        elif not short and rsi >= 70:
            out.append({"name": f"{read['label']} RSI",
                        "detail": f"RSI {rsi:.0f} — already overbought, so this is a poor "
                                  "place to start a long"})

    stoch = read.get("stoch") or {}
    if short and stoch.get("state") == "oversold":
        out.append({"name": f"{read['label']} Stochastic",
                    "detail": f"%K {stoch['k']:.0f} — oversold, a bounce is more likely "
                              "than fresh downside from here"})
    elif not short and stoch.get("state") == "overbought":
        out.append({"name": f"{read['label']} Stochastic",
                    "detail": f"%K {stoch['k']:.0f} — overbought, a pullback is more "
                              "likely than fresh upside from here"})

    return out


def pick_block(blocks: list[dict], direction: str) -> dict | None:
    """The block a trade in this direction would actually use.

    A short needs a SELL block above price; a long needs a BUY block below it. Among
    those, an active one beats a fresh one beats a tested one, and newer beats older.
    """
    want = "sell" if direction == "short" else "buy"
    rank = {"active": 0, "fresh": 1, "tested": 2, "distant": 3}
    usable = [b for b in blocks if b["kind"] == want and b["status"] in rank]
    if not usable:
        return None
    usable.sort(key=lambda b: (rank[b["status"]], -b["index"]))
    return usable[0]


def build_plan(direction: str, block: dict | None, read: dict,
               min_rr: float = MIN_REWARD_RISK) -> dict:
    """Entry, stop and target as LEVELS — the zone, its far edge, and the next level along.

    The target is the first structural level that pays `min_rr`, walking outward — not the
    nearest one, which on live data almost always paid under 1:1. Every candidate is a real
    swing level; choosing a further one moves no number and invents nothing. When no level
    pays it, that is reported (`meets_min`) rather than papered over.

    Also returns an `r_levels` ladder at 1R/2R/3R off the stop distance, for scaling out.
    Those are arithmetic rather than structure, and the structural target stays the one
    the reward:risk is measured against.

    Returns `available: False` with a reason rather than inventing numbers when the chart
    doesn't offer them. A missing target is the common case and it is a real finding: it
    means there is no clear structural level to aim at, so the trade has no defined exit.
    """
    price = read["price"]
    if not block:
        return {"available": False,
                "reason": f"no usable {'sell' if direction == 'short' else 'buy'} order "
                          "block on the 4H — nothing impulsive has left a zone to trade back into"}

    short = direction == "short"
    entry_low, entry_high = block["bottom"], block["top"]
    # The stop sits beyond the block's far edge: price there means the block failed.
    buffer = OB_INVALIDATION_BUFFER_PCT / 100
    stop = entry_high * (1 + buffer) if short else entry_low * (1 - buffer)
    # Entry is the NEAR edge — the side price reaches first on its way into the zone, so
    # the bottom for a short and the top for a long. Using the midpoint instead assumes a
    # fill halfway through the zone, which both flatters the risk and is not where the
    # first touch happens: on BTC it turned a 4.5:1 setup into a 7.9:1 one purely by
    # measuring the stop from a price that had not been reached yet.
    #
    # UNLESS price is already in the zone, where "the side price reaches first on its way
    # in" describes an arrival that has already happened. Taking the near edge then names
    # a price on the far side of spot — for a short, BELOW it — so the plan reads as
    # "sell lower than you can right now", which is the chasing the zone exists to avoid.
    # It also measures risk from a fill that has not happened, inflating the stop
    # distance: live BTC showed 0.37 reward:risk against the 1.97 the same stop and
    # target give at market. In the zone, the entry is the price in front of you.
    in_zone = entry_low <= price <= entry_high
    entry = price if in_zone else (entry_low if short else entry_high)

    # The target is a structural level in the trade's direction — a place the chart has
    # already reacted to, never a multiple of the stop.
    #
    # WHICH level is the question. Taking the nearest one made almost every setup pay less
    # than 1:1 (live: BTC 0.84, SOL 0.54), and the reason is not that the chart is stingy
    # — it is that the nearest level is simply the first place price is likely to pause,
    # not the only place it can go. The levels beyond it are equally real: BTC's fourth
    # support paid 2.34 on the same entry and the same stop.
    #
    # So this walks OUTWARD to the first level that pays `min_rr`. Nothing is invented and
    # no number is bent — the candidates are exactly the swing levels the chart produced,
    # and the stop does not move. The nearest level is still reported, because it is where
    # the trade will meet its first resistance on the way and a sensible place to scale.
    levels = read["support"] if short else read["resistance"]
    candidates = [l for l in levels if (l["price"] < entry if short else l["price"] > entry)]
    risk = abs(stop - entry)

    first_level = candidates[0] if candidates else None
    target = None
    if risk and candidates:
        target = next((l for l in candidates
                       if abs(entry - l["price"]) / risk >= min_rr), None)
    # No level out there pays the minimum. Report the best the chart DOES offer and say
    # so, rather than reaching for a price nothing has traded at to make the ratio work.
    meets_min = target is not None
    if target is None and candidates:
        target = candidates[-1]

    reward = abs(entry - target["price"]) if target else None

    # Scaling-out markers at whole multiples of the risk. These are arithmetic, not
    # analysis: 2R is simply twice the distance to the stop, and the chart may have
    # nothing there at all. They are deliberately SECOND to the structural target, which
    # is a level price has already reacted to. Leading with an R ladder would make every
    # setup read a tidy 1:3 and quietly bury the finding that this one only offers 0.6.
    r_levels = [{"n": n, "price": entry - n * risk if short else entry + n * risk}
                for n in R_LADDER] if risk else []

    # NOT offered: a limit entry at the zone's far edge, as a way to improve a poor ratio.
    # It was built and measured first, and it is fake. The stop is the far edge plus
    # OB_INVALIDATION_BUFFER_PCT, so entering AT that edge makes the risk exactly the
    # buffer — 0.50% every time, on every coin, by construction. It reported 17:1 on BTC
    # and 48:1 on ETH, numbers that describe a constant rather than a chart, and each one
    # sat inside the timeframe's own median bar move (0.51%, 0.62%). A stop inside the
    # noise is not a tight stop. Don't reintroduce this without a stop rule that comes
    # from the chart, and note that inventing one is what this module exists to avoid.

    return {
        "available": True,
        "direction": direction,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "entry": entry,
        "stop": stop,
        "target": target["price"] if target else None,
        "target_time": target.get("time") if target else None,
        "risk_pct": risk / entry * 100 if entry else None,
        "reward_pct": (reward / entry * 100) if (reward and entry) else None,
        "rr": (reward / risk) if (reward and risk) else None,
        "r_levels": r_levels,
        "min_rr": min_rr,
        "meets_min": meets_min,
        "first_level": first_level["price"] if first_level else None,
        "first_level_rr": (abs(entry - first_level["price"]) / risk
                           if (first_level and risk) else None),
        "block": block,
        "status": block["status"],
        "price_in_zone": in_zone,
        # "market" when price is already in the zone, else the edge it will reach first.
        "entry_basis": "market" if in_zone else "near edge",
        "no_target_reason": (None if target else
                             "no prior swing level beyond the entry on this timeframe, so "
                             "there is no structural target — the chart doesn't offer one"),
        "below_min_reason": (None if (meets_min or not target) else
                             f"no level on this chart pays {min_rr:g}:1 from this entry — "
                             f"the furthest one offers "
                             f"{(reward / risk):.2f}:1" if (reward and risk) else None),
    }


def decide(higher: dict, four_hour: dict, entry_tf: dict | None = None,
           weekly_trend: str | None = None) -> dict:
    """Weigh the timeframes into a direction, then build the plan from 4H levels.

    The senior timeframe governs. A 4H long inside a daily downtrend is a counter-trend
    bounce, and calling it simply "long" is exactly where timeframe confusion starts — so
    it is scored, labelled as counter-trend, and its conviction is cut.
    """
    factors: list[dict] = []

    # Weekly first, because that is the order the method goes in: the senior trend decides
    # which direction is worth taking before anything smaller gets a say.
    if weekly_trend in ("bullish", "bearish"):
        factors.append({"name": "Weekly structure",
                        "points": 2 if weekly_trend == "bullish" else -2,
                        "weight": 2, "detail": f"weekly swings are {weekly_trend}"})

    # The daily is weighted double for the same reason the weekly is in assessment.py:
    # it sets the context the 4H move happens inside.
    for f in _trend_factors(higher):
        factors.append(dict(f, points=f["points"] * 2, weight=2))
    for f in _trend_factors(four_hour):
        factors.append(dict(f, weight=1))
    # The entry timeframe deliberately gets NO vote on direction. It is there to time an
    # entry, which is the job the method gives it; letting an hour of price action argue
    # with the daily trend is how a plan gets talked out of itself.

    score = sum(f["points"] for f in factors)
    higher_trend = higher.get("trend", "unclear")
    four_trend = four_hour.get("trend", "unclear")

    # Direction comes from the TREND evidence alone. Oscillators get no vote here.
    if score >= MIN_DIRECTION_SCORE:
        direction = "long"
    elif score <= -MIN_DIRECTION_SCORE:
        direction = "short"
    else:
        direction = "none"

    # Only now, with a side chosen, ask whether this is a sensible place to take it.
    brakes: list[dict] = []
    for read in (higher, four_hour, entry_tf):
        if read:
            brakes.extend(_brake_factors(read, direction))

    # Counter-trend means fighting a SENIOR timeframe — and the weekly is senior to the
    # daily, so a long under a bearish weekly counts even when the daily has turned up.
    opposed = "bearish" if direction == "long" else "bullish"
    against = [name for name, trend in (("weekly", weekly_trend), ("daily", higher_trend))
               if trend == opposed]
    counter_trend = bool(against) and direction != "none"
    conflicted = (higher_trend in ("bullish", "bearish")
                  and four_trend in ("bullish", "bearish")
                  and higher_trend != four_trend)

    # Brakes never flip the side; they say "not here, not yet".
    timing = "ready"
    if len(brakes) >= STRETCHED_BRAKE_COUNT:
        timing = "stretched"
    elif brakes:
        timing = "caution"

    if direction == "none":
        plan = {"available": False,
                "reason": f"the trend evidence doesn't agree (score {score:+d} across "
                          f"{len(factors)} checks) — no side has enough behind it"}
    else:
        plan = build_plan(direction, pick_block(four_hour.get("blocks", []), direction),
                          four_hour)

    # Conviction is the share of trend evidence pointing one way, cut for a counter-trend
    # trade and again when momentum is stretched against the entry.
    possible = sum(f["weight"] for f in factors) or 1
    conviction = min(1.0, abs(score) / possible)
    if counter_trend:
        conviction *= 0.5
    if timing == "stretched":
        conviction *= 0.6
    elif timing == "caution":
        conviction *= 0.85

    return {
        "direction": direction,
        "score": score,
        "factors": factors,
        "brakes": brakes,
        "timing": timing,
        "conviction": conviction,
        "counter_trend": counter_trend,
        "conflicted": conflicted,
        "plan": plan,
        "against": against,
        "summary": _summarise(direction, higher_trend, four_trend, against,
                              timing, brakes, plan),
    }


def analyse_coin(symbol: str, with_15m: bool = False) -> dict:
    """The whole top-down read for one coin, fetching what it needs.

    API cost: ONE CoinGecko call for the daily/weekly trend, plus two Binance calls (three
    with 15m) for the intraday candles. The split matters because CoinGecko's free tier is
    the binding constraint at roughly five requests a minute, and Binance's public data
    host is far more generous — so moving the intraday work there buys both better data
    and more headroom. On a coin with no Binance spot pair this falls back to one extra
    CoinGecko call, resampled, exactly as it worked before.
    """
    from agent.market_data import coin_intraday, coin_price_history
    from agent.structure import DAILY_SWING_PCT, WEEKLY_SWING_PCT, to_weekly

    out: dict = {"symbol": symbol.upper(), "unavailable": []}

    # --- senior timeframes: the existing daily/weekly thresholds, left alone on purpose.
    daily_points = coin_price_history(symbol, days=365)
    if len(daily_points) < 60:
        return {**out, "available": False,
                "reason": "not enough daily history to read a higher-timeframe trend"}
    weekly_read = analyse(to_weekly(daily_points), WEEKLY_SWING_PCT)
    daily_read = analyse(daily_points, DAILY_SWING_PCT)
    daily_bars = [{"time": p["date"], "close": p["close"],
                   "high": p["close"], "low": p["close"]} for p in daily_points]
    daily_full = read_timeframe(daily_bars, "Daily")
    # Keep the project's long-standing daily threshold rather than the adaptive one, so
    # this page and the structure panel never disagree about the same chart.
    daily_full["structure"] = daily_read
    daily_full["trend"] = daily_read.get("trend", "unclear") if daily_read.get("available") else "unclear"
    daily_full["event"] = daily_read.get("event") if daily_read.get("available") else None

    # --- 4H, 1H and 15m: real exchange candles where the pair is listed.
    #
    # Binance first, because it answers the three things a CoinGecko close series cannot:
    # true highs and lows (so wicks and the Stochastic are honest), each bar's own volume
    # (CoinGecko reports a rolling 24-hour total at every point), and real order flow from
    # the taker-buy share. It also reaches back 66 days at 4H against CoinGecko's 30.
    #
    # Not every coin that trades perpetuals has a Binance spot pair, so the resampled
    # CoinGecko path stays as the fallback rather than being deleted. Whichever one runs
    # is recorded, because the page has to say which it is: the two differ in quality, and
    # a chart that silently changes meaning is worse than one that admits what it is.
    from agent.market_data import binance_klines

    four_bars = binance_klines(symbol, "4h", BINANCE_4H_BARS)
    hour_bars = binance_klines(symbol, "1h", BINANCE_1H_BARS) if four_bars else []
    if len(four_bars) >= 60 and len(hour_bars) >= 60:
        out["candle_source"] = "binance"
        four = read_timeframe(four_bars, "4H")
        one_hour = read_timeframe(hour_bars, "1H")
    else:
        out["candle_source"] = "coingecko"
        hourly = coin_intraday(symbol, days=30)
        if len(hourly) < 120:
            return {**out, "available": False,
                    "reason": "neither Binance nor CoinGecko returned enough intraday "
                              "history to build a 4H chart"}
        four = read_timeframe(resample(hourly, HOURS_PER_4H), "4H")
        one_hour = read_timeframe(resample(hourly, 1), "1H")

    fifteen = None
    if with_15m:
        try:
            if out["candle_source"] == "binance":
                fine = binance_klines(symbol, "15m", BINANCE_15M_BARS)
                if len(fine) >= 60:
                    fifteen = read_timeframe(fine, "15m")
            else:
                five_min = coin_intraday(symbol, days=1)
                if len(five_min) >= 60:
                    fifteen = read_timeframe(resample(five_min, FIVE_MIN_PER_15M), "15m")
        except Exception:  # noqa: BLE001 - entry timing is a bonus, not the read
            out["unavailable"].append("15m")
        if fifteen is None and "15m" not in out["unavailable"]:
            out["unavailable"].append("15m")

    weekly_trend = (weekly_read.get("trend") if weekly_read.get("available") else None)
    entry_read = fifteen or one_hour
    verdict = decide(daily_full, four, entry_read, weekly_trend)

    return {
        **out,
        "available": True,
        "price": four["price"],
        "weekly": weekly_read,
        "daily": daily_full,
        "four_hour": four,
        "one_hour": one_hour,
        "fifteen_min": fifteen,
        **verdict,
    }


def _summarise(direction: str, higher_trend: str, four_trend: str, against: list[str],
               timing: str, brakes: list[dict], plan: dict) -> str:
    if direction == "none":
        return (f"No side. The higher timeframe is {higher_trend} and the 4H is "
                f"{four_trend}; there isn't enough agreement to lean either way.")
    side = direction.upper()
    if against:
        fighting = " and the ".join(against)
        lead = (f"{side}, but against the {fighting}. That makes it a counter-trend "
                "trade — the kind that has to be right quickly.")
    elif higher_trend == four_trend:
        lead = f"{side}, with the higher timeframe and the 4H both {four_trend}."
    else:
        lead = f"{side}. Higher timeframe {higher_trend}, 4H {four_trend}."

    if timing == "stretched":
        lead += (" Momentum is already stretched that way on "
                 f"{len(brakes)} readings, so this is a poor place to enter — the trend "
                 "is right but the price isn't.")

    if not plan.get("available"):
        return f"{lead} {plan.get('reason', '')}".strip()
    if plan.get("price_in_zone"):
        return f"{lead} Price is inside the entry zone now."
    if plan.get("status") == "distant":
        return (f"{lead} The zone is {abs(plan['block']['distance_pct']):.0f}% away — "
                "this setup has already run, so it is context rather than a live entry.")
    return f"{lead} Waiting for price to trade back into the zone."

# CLAUDE.md

## Project
A multi-step **markets research agent** for crypto and US stocks, built on **LangGraph**.
Ask it a markets question; it plans the research, gathers live evidence, critiques its own
coverage and loops back to fill gaps, writes a cited report, and finishes with a
professional-style analyst view. Portfolio project #3 for the owner (an AI engineer), and
the one that demonstrates *agentic* skills specifically: stateful orchestration,
reflection, tool use, human-in-the-loop, and evaluation.

The owner is comfortable with Python but new-ish to agent frameworks: explain changes in
plain language and prefer small, readable code over clever abstractions.

## Current state
All planned milestones are **built, verified end to end, and committed** (13 commits):

1. Scaffold + **Planner** node
2. **Researcher** node + live-data tools
3. **Critic** node + conditional **loop-back** (reflection) — both branches verified
4. **Synthesizer** node — cited report
5. Computed **technical indicators** (RSI/EMA)
6. **Human-in-the-loop** plan review (`--review`)
7. **RSS news** tool (dated headlines, incl. Yahoo per-ticker feeds)
8. **Fundamentals** live (Alpha Vantage key set)
9. **Analyst** node (professional-investor view)
10. **Evaluation harness** (trajectory metrics + LLM-as-judge) + recorded baseline

## The graph
```
START → planner → [human_review*] → researcher → critic ─┬─(gaps, under cap)→ researcher
                                                          └─(complete/cap)──→ synthesizer
                                                                              → analyst → END
* only when built with review=True (the --review flag)
```
- **Planner** — decomposes the question into ≤5 sub-questions, each tagged
  `price | technicals | fundamentals | earnings | news | macro` plus the tickers it
  concerns. `earnings` is stocks-only (quarterly results); `fundamentals` is valuation
  ratios. They're separate tags so a question only pays the extra Alpha Vantage calls
  when it actually needs quarterly data.
- **Researcher** — routes each sub-question to the right tool, then distills all raw tool
  output into findings in **one batched LLM call**. Appends to `evidence`.
- **Critic** — judges coverage; if important gaps remain it emits targeted follow-up
  sub-questions and the conditional edge loops back.
- **Synthesizer** — balanced cited report + "what's uncertain" + fixed disclaimer.
- **Analyst** — a **long-horizon value investor**: quality first (margins, ROE, growth
  consistency), then price vs earnings power and margin of safety, with the multi-year
  annual EPS record weighted above any single quarter and technicals demoted to entry
  timing. Outputs stance (Accumulate/Hold/Trim/Avoid/Watch), conviction, horizon
  (default: years), a business-quality read, a valuation read, reasoning,
  **invalidation conditions**, and key risks.

## Environment
- Use the venv in `./venv` for every install and run (`venv\Scripts\python.exe` on Windows).
- Python 3.10+ (built on 3.13).
- All config via environment variables in `.env` (see `.env.example`). Never hardcode,
  print, or commit secrets. `.env` is git-ignored.
- Run (CLI): `python main.py "your question"`, add `--review` for the human gate.
- Run (UI): `streamlit run streamlit_app.py` — streams progress node-by-node and turns
  the review gate into approve/revise/cancel buttons. It imports the agent directly;
  there is deliberately **no separate backend** to keep the stack small.
- Evaluate: `python -m eval.evaluate [--no-judge] [--limit N]`.

## Data sources (all free tiers)
| Concern | Source | Notes |
|---|---|---|
| Crypto price + technicals | CoinGecko | keyless; slow (~19s/call), aggressive rate limits |
| Stock price + technicals | Twelve Data | free key; ~8 req/min |
| Stock fundamentals | Alpha Vantage `OVERVIEW` | free key; **~25 req/day** — degrades to "unavailable" |
| Quarterly results | Alpha Vantage `EARNINGS` + `INCOME_STATEMENT` | **2 calls** per stock; only for `earnings` sub-questions |
| News | RSS via feedparser | CoinDesk/Cointelegraph/Decrypt; CNBC/Yahoo/MarketWatch **+ Yahoo per-ticker** |
| Macro / supplementary | DuckDuckGo (`ddgs`) | keyless |

Indicators are computed locally: **Wilder's RSI(14)**, **EMA13/EMA21**, with a
plain-language momentum read — same approach as the owner's Telegram bot.

## Model gotchas (2026, learned the hard way)
- The API key has the **Gemini 3.x** family. `gemini-2.5-flash` and `gemini-2.0-flash`
  return **404 "no longer available to new users"**; `gemini-flash-latest` has 503'd under
  load. **Pinned `GEMINI_MODEL=gemini-3.5-flash-lite`** (works, more free headroom).
- `gemini-3.6-flash` free tier is only **20 requests/day** — it's used for the *judge*
  only, deliberately different from the generation model.
- Gemini 3.x **ignores `temperature`** (warns) and returns `content` as a **list of
  blocks**, not a string → always normalize with `to_text()` in `agent/llm.py`.
- Windows consoles are cp1252: `main.py` forces UTF-8 stdout, and printed output uses
  ASCII arrows, or LLM text with `→`/curly quotes crashes the CLI.
- The checkpointer must be given a `JsonPlusSerializer(allowed_msgpack_modules=[…])`
  listing our Pydantic state models, or LangGraph warns that restoring them will be
  blocked in a future version.
- **Logging proxy (2026-10-25):** `GOOGLE_GEMINI_BASE_URL` in .env routes Gemini calls
  (agent AND judge) through `../llm_proxy`, which logs model/status/tokens/retries. This
  project uses pydantic-settings, which does NOT export .env into `os.environ`, so the
  SDK can't pick the variable up by itself — `gemini_base_url()` in `agent/llm.py`
  passes `base_url=` explicitly, and returns None (Google directly) if the proxy's
  `/_proxy/health` doesn't answer. Unset in CI, so tests never touch the network.

## The Setups page (`pages/5_Setups.py` + `agent/setups.py`)
A 4H trade-setup reader, built to the owner's own top-down method: trend on the weekly and
daily, structure and **order blocks** on the 4H, entry timing on 1H/15m, with RSI,
Stochastic and MACD. Deterministic — no LLM anywhere on this page.

- **Universe = top 5 by derivatives OPEN INTEREST, not by volume.** A volume ranking is
  topped by stablecoins (live check: USDT $42.9B, BTC $29.7B, USDC $13.3B), and "long or
  short USDT?" is not a question. OI is where leveraged directional money sits and
  excludes stables structurally, without a hand-kept exclusion list.
- **The plan is built from LEVELS, never from multiples.** Entry is an order block, the
  stop is just beyond its far edge, the target is a structural level. No ATR multiple, no
  fixed R:R. This is the main defence against quietly fitting parameters — the levels are
  places the chart actually has. When there is no level to aim at, the target is reported
  as ABSENT, never invented.
- **The target is the first level that pays `MIN_REWARD_RISK` (2.0), walking OUTWARD —
  not the nearest one** (changed 2026-12-17; the owner's rule is "1:2 at least"). Taking
  the nearest level made almost every live setup pay under 1:1 — BTC 0.84, SOL 0.54 — and
  the reason is not that the chart is stingy: the nearest level is the first place price
  is likely to *pause*, not the only place it can go. On the same entry and the same stop,
  BTC's fourth support paid 2.34. Every candidate is a swing level the chart already
  produced, so choosing a further one invents nothing and moves no price. The nearest is
  still reported as `first_level` — where to expect the first reaction and scale.
  Four tests pin this, including the two that matter: the target is ALWAYS one of the
  chart's own levels at any minimum, and raising the minimum never moves entry or stop.
- **When no level pays the minimum, the page says SKIP** (`meets_min: False`) and reports
  the best the chart does offer. It must never reach for a price nothing has traded at to
  make the ratio work — that is an R-multiple target wearing a disguise, and it is the
  exact thing this module exists to avoid.
  Seen live on 2026-12-18: SOL read SHORT at 1.47R with nothing on the chart paying
  2:1, and the page said skip instead of stretching the target.
- The minimum is a **slider on the page**, because it is a rule about which setups are
  worth taking and so belongs to the trader. It rebuilds the plan from the ALREADY CACHED
  read, so it costs no API call and cannot move a price — by then the levels and the stop
  are fixed.
- **REJECTED, do not rebuild: a "limit entry at the zone's far edge" to rescue a poor
  ratio.** It was built and measured first. The stop is the far edge plus
  `OB_INVALIDATION_BUFFER_PCT`, so entering AT that edge makes the risk exactly the
  buffer — 0.50%, on every coin, by construction. It reported 17:1 on BTC and 48:1 on
  ETH: numbers describing a constant, not a chart. Every one also sat inside the
  timeframe's own median bar move (0.51%, 0.62%), and a stop inside the noise is not a
  tight stop. Reintroducing it needs a stop rule that comes from the chart, and inventing
  one is what this module refuses to do.
- **Entry is the NEAR edge of the zone** (bottom for a short, top for a long) — the side
  price reaches first. Measuring from the midpoint assumes a fill that may never happen
  and flatters the risk: on live BTC it turned a 2.51 R:R into 7.91.
- **The swing threshold is derived, not picked.** `median |bar-to-bar move| x 3`, clamped
  to 1–8%. Validated against the hand-picked constants already in `structure.py`: it
  returns 4.85% for SOL daily where a human chose 5.0%, and ~2.4% on 4H (≈20 swings a
  month). That is a CALIBRATION check, not a backtest.
- **RSI and the Stochastic never choose a side — they are brakes only.** The first version
  let oversold vote for a long and scored a chart in a clear downtrend as **+6 LONG**: it
  read the downtrend itself as a buy signal. They may now only argue against entering
  where the trend already points, producing a `timing` of ready/caution/stretched. Do not
  "simplify" this back into a symmetric score.
- The **entry timeframe gets no vote on direction** either; 1H/15m exist to time an entry.
- Weekly and daily are weighted double. Counter-trend is judged against **both** (a long
  under a bearish weekly counts even if the daily has turned up).
- MACD has a dead band (`MACD_FLAT_PCT = 0.1`% of price): live ARB's 1H histogram was
  0.03% of price — noise — and was casting a directional vote.
- **Intraday candles come from BINANCE, not CoinGecko** (`binance_klines` in
  `market_data.py`, added 2026-12-17). Use `data-api.binance.vision`, Binance's public
  market-data host: `api.binance.com` refuses the connection from the owner's network
  (TCP-level, not an API block) — don't "fix" that by switching hosts back. No key, no
  account, no new Python dependency. This is what makes three things possible that a
  close-only series cannot do honestly: true highs and lows (so wicks and the Stochastic
  are real), each bar's OWN volume, and genuine order flow. 400 bars at 4H is ~66 days
  against CoinGecko's 30. A coin with no Binance spot pair falls back to the old resampled
  path, and the page says which one it used — `candle_source` on the read.
- **CVD is real, not a proxy.** A kline reports how much of its volume the aggressor
  BOUGHT, so the rest was sold into the bid: `delta = 2 x taker_buy - volume`. Never infer
  delta from whether a candle closed green — it would look identical, agree with price by
  construction, and mean nothing. On the CoinGecko fallback the flow panel is simply
  ABSENT, which is the honest answer. A test pins the case that separates them: a bar that
  closes UP on negative delta.
- **Bars carry the exchange's OPEN time** (its own convention, and what every candle chart
  shows). Close-stamping was tried and reads worse exactly where it matters: the bar still
  forming would be labelled four hours into the future. The unfinished bar is flagged
  `closed: False` rather than being dropped — it holds the live price.
- **API cost**: the ranking is 1 CoinGecko call and a full read is 1 more (daily/weekly
  trend), plus 2-3 to Binance, whose limits are far more generous. Runs behind a button
  and caches 30 min. CoinGecko's ~5 calls/minute is still the binding constraint, which is
  most of why the intraday work moved off it.
- **Remaining data limits**: the daily and weekly trend still come from CoinGecko closes,
  so those two timeframes have no real wicks (the Setups page and the Structure page agree
  because of it — don't move them without checking that). 15m on the fallback path reaches
  back only 24h, so it is timing only.
- **Validated against a real hand-drawn chart**: on the owner's ARB/USDT 4H setup the code
  independently found the same blue resistance line (0.1163 vs 0.1160 drawn) and the same
  take-profit support (0.0947 vs 0.0946 drawn).
- **Entry is the near edge, EXCEPT when price is already in the zone** — then it is the
  market price. "The side price reaches first on its way in" describes an arrival, and
  once price is inside, the near edge is on the far side of spot: for a short it read
  "sell lower than you can right now". It also measured risk from a fill that had not
  happened, showing 0.37 reward:risk where the same stop and target give 1.97 at market.
  Three tests pin this, including the bare property — a short never enters below spot,
  a long never above it.
- **The chart is TradingView's own lightweight-charts**, not Altair
  (`setup_tv_chart` in `ui_common.py`; `streamlit-lightweight-charts`, the one dependency
  added for it). Altair pans by binding an interval selection to its scales, but a bound
  scale picks its own opening domain and ignores the scale's `domain`, the selection's
  `value`, a fixed pixel width and binding one axis alone — it opened on ~2.6x the series
  every time. Don't retry those. The library has no rectangle primitive either, so each
  zone is a **Baseline series** flat at the zone's top with its base at the bottom, and a
  level is a **Line series holding a constant** (the wrapper does not expose
  createPriceLine). Passing two charts makes the component sync their time scales, which
  is how the volume panel follows the price panel.
- **Drag-to-pan and wheel-zoom work, but only drag needs a real mouse to check.** Wheel
  zoom is verifiable from browser automation (confirmed on both a one-panel and a
  two-panel chart). Drag-to-pan is NOT: the automation tool's drag, and three hand-built
  pointer/mouse sequences dispatched inside the component's iframe, all moved the
  crosshair and left the candles still. The owner confirmed by hand on 2026-12-18 that
  dragging does pan. So a future session should NOT read "automation can't pan it" as a
  bug and go hunting - ask the owner to drag it instead. One theory was tested and
  DISPROVED on the way: the component syncing panel ranges to each other is not the
  cause, because a single-panel chart refuses the same synthetic drag.
- **A quirk in the component, harmless but worth knowing**: its frontend does
  `Array(n).fill(useRef(null))`, so every panel shares ONE ref and all the charts are
  created inside the LAST container div. The stacked layout is a side effect of that, not
  a layout we asked for. It renders correctly; don't be surprised by it when touching
  panel sizing.
- **Only the plan's own block and target level are drawn.** Every other zone and level is
  context and belongs in the panel below; drawing them all merged into one unreadable
  slab.
- **NOT backtested.** The reward:risk shown is arithmetic off two levels, not an expected
  return. Same posture as everything else here.

## Decisions and rules
- **No RAG.** Markets are a real-time domain, so a fixed vector store would be stale on
  arrival. The backbone is live-data tools. (Revisit only if document-heavy sub-tasks like
  SEC filings or earnings transcripts are added — that's the one place RAG would fit.)
- **The loop must always terminate.** The critic increments `loops`; the router forces the
  exit at `MAX_CRITIC_LOOPS`. Never remove that guard.
- **One shared LLM** powers the reasoning nodes today. Per-node models are supported
  (`get_llm(temperature=…)`) but not needed; the **judge must stay a different model**.
- **Honesty is a feature, not decoration.** Findings must say "unavailable" rather than
  guess; the report keeps a "what's uncertain" section; the analyst must weigh conflicting
  signals and state **invalidation conditions**; every output carries a disclaimer.
- **Crypto is never forced into the value framework.** It has no earnings or cash flows,
  so intrinsic-value and margin-of-safety methods don't apply. The analyst must say so
  plainly, judge adoption/flows/supply/regulation instead, and lower its conviction.
  Never let it fake a valuation.
- **The analyst gives no position sizes, no price targets, and no personalised
  instructions.** It is an interpretation of evidence, not advice — an LLM persona has no
  validated track record. (Same posture as the owner's Telegram bot, whose backtest found
  no validated edge.)
- **Don't dress up eval numbers.** The bundled dataset is small and easy; a 1.00 baseline
  is a *green baseline*, not proof of quality. Its value is regression detection.
- **The trade plan also carries a 1R/2R/3R ladder**, and it is deliberately SECOND to the
  structural target. The owner asked for a chart like a published setup card, which put
  TP1/TP2/TP3 at risk multiples — that is why such cards always read a tidy 1:3. Leading
  with the ladder would make every setup look like that and bury the finding that this one
  pays 0.6. The headline reward:risk stays measured against the level. A test pins it.
- **Position sizing** (`position_size` in `ui_common.py`) is the one number on the page
  that depends on something only the owner knows, so it sits behind two inputs and defaults
  to nothing clever: units = (equity x risk%) / distance-to-stop. It reports leverage
  (notional ÷ equity) without opinion, and says plainly that a stop only caps the loss
  while it actually fills at its price.
- **Chart presentation rules** (from the setup-card mockup, 2026-12-17): only the plan's
  own order block and target are drawn; entry/stop/target/R-ladder carry chips on the
  price axis; the plan's bands project past the live candle into empty slots
  (`_tv_future`, median gap so one missing bar can't stretch it); the panels share ONE
  time axis, on the lowest; and the moving averages are named in a footer legend rather
  than on the price scale, because a series `title` renders as its own axis chip and four
  of them crowded out the three numbers a trade is placed on.
- **Grade is a LETTER, never a score out of 100.** Conviction is the share of weighted
  trend evidence agreeing across a handful of checks. "A+ (92/100)" is exactly the kind of
  false precision this project refuses elsewhere.
- Ask before adding dependencies beyond: langgraph, langchain-core,
  langchain-google-genai, httpx, feedparser, ddgs, pydantic(-settings), python-dotenv,
  streamlit (added for the UI), streamlit-lightweight-charts (owner approved 2026-12-17,
  for the draggable Setups chart — see "The Setups page" for why Altair could not do it).
- Update this file whenever a decision changes; it is the project's single source of truth.

## Measured baseline
Bundled 3-question dataset (NVDA valuation, BTC risks/catalysts, AAPL vs ETH):
ticker recall **1.00**, focus coverage **1.00**, data availability **1.00**, source
diversity **7.7**/run, 1 critic pass each; judge scores — report faithfulness **1.00**,
relevance **1.00**, analyst groundedness **1.00**. See the honesty caveat above.

## Possible next steps (none blocking)
- **Harder eval cases** (obscure tickers, ambiguous questions, deliberately missing data) —
  the single most useful improvement, since the current set is too easy to be informative.
- A **non-Gemini judge** for genuine independence.
- Persisted run history to track metrics over time.
- A simple UI (the owner has a Next.js frontend pattern from the RAG project).
- Sector/peer comparison, or SEC-filing analysis (the one RAG-shaped extension).

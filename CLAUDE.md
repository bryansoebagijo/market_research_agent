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
  stop is just beyond its far edge, the target is the **next structural level** (nearest
  swing low below for a short). No ATR multiple, no fixed R:R. This is the main defence
  against quietly fitting parameters — the levels are places the chart actually has. When
  there is no level to aim at, the target is reported as ABSENT, never invented.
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
- **API cost**: the ranking is 1 call; a full read is 2 more (3 with 15m), because the one
  `days=30` hourly fetch serves BOTH the 4H structure and the 1H entry read. Runs behind a
  button and caches 30 min, since the free tier allows ~5 calls/minute.
- **Data limits**: no real OHLC on the free tier, so bars are resampled from closes and
  have no wicks — every level needs a *close* beyond it, which is stricter than a candle
  chart. CoinGecko's volume is a ROLLING 24h total, so it must never be summed across
  buckets. 15m reaches back only 24h (`days=1` → 5-min points), so it is timing only.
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

# algorithm_trading

A local app for building and backtesting daily trading strategies, starting with the
portfolio optimization models from a financial optimization course.
Design doc: [Algo lab: first strategy and app design](https://claude.ai/artifact/NpTSmwZbxffcKr6wBn2GXz).

*Personal research tool, not financial advice.*

## Quick start

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate
pip install -e .[dev]
python -m pytest -q                # offline tests on synthetic data
python -m algo run configs/min_variance_us10.yaml
```

The run fetches any missing prices from Yahoo into the price store, runs the strategy and
its benchmarks from the same first day, prints a comparison table and saves every run to
`data/algo/runs.db`.

### Share prices with finance_hub

The price code in `core/` is copied from finance_hub (see `core/VENDORED.md`). Set
`FINANCE_HUB_DATA` to finance_hub's `data` folder and both apps use the same
`investor/prices.db`, so a price is downloaded once.

## How it fits together

| Module | Job |
|---|---|
| `core/prices/` | Yahoo download and the shared SQLite price store (vendored, don't edit here) |
| `algo/data.py` | Builds a panel of total-return prices (close + reinvested dividends), one calendar, short gaps forward-filled, long gaps refused |
| `algo/strategies/` | A strategy maps history up to day t to target weights. `min_variance`, `max_sharpe`, `risk_parity`, `black_litterman`, `equal_weight`, `buy_and_hold` |
| `algo/optimize.py` | The models: Ledoit-Wolf covariance, long-only min variance and max Sharpe with a weight cap and an L1 turnover penalty, momentum return estimate, risk parity, Black-Litterman posterior and mean-variance (cvxpy) |
| `algo/engine.py` | The only place that trades: decisions at the close of t fill at the close of t+1, costs in bps per side, a no-trade band |
| `algo/metrics.py` | CAGR, volatility, Sharpe, max drawdown, turnover and costs, measured from the first trade |
| `algo/signals.py` | Monthly IC and top-minus-bottom tests of momentum and quality signals |
| `algo/valuation.py` | Valuation bands for a watchlist: point-in-time TTM EPS from your own CSV, trailing P/E (or P/B) percentile, buy and sell prices |
| `algo/fundamentals.py` | Point-in-time 10-K figures from SEC and the quality scores built on them |
| `algo/rebalance.py` | Rebalancing intervals and no-trade bands compared on the same strategy |
| `algo/significance.py` | Bootstrap test of each Sharpe gap against a benchmark |
| `algo/runs.py` | Saves config, git commit, equity, weights and trades per run |
| `configs/*.yaml` | One file per backtest |

### Engine rules worth knowing

- **No look-ahead by construction.** The engine slices history to day t before calling the
  strategy, and fills at the next close. `tests/test_engine.py` checks both.
- **Costs and the band.** An order is placed only when some weight is more than `band` away
  from target; then the whole portfolio moves to target and pays `cost_bps` on traded value.
- **Same start for everyone.** Benchmarks start trading on the main strategy's first
  decision day, so the warm-up year doesn't favour anyone.
- **Long only, no leverage.** Weights below 0 or summing above 1 are refused; anything under 1
  stays in cash at 0 %.

## First strategy: rolling minimum variance

Every day: Ledoit-Wolf covariance of the last 252 daily returns, then

    min  w' S w + lambda * ||w - w_prev||_1    s.t.  sum(w) = 1,  0 <= w <= 0.25

on ten stocks that were already mega caps at the end of 2014 (AAPL, MSFT, AMZN, GOOGL, JPM,
JNJ, XOM, PG, KO, WMT), compared with equal weight (monthly reset) and SPY. Expect lower
volatility and drawdown than equal weight at similar or lower return; a much better
result points to a bug before it points to an edge.

## Third strategy: risk parity (equal risk contribution)

Each stock contributes the same share of portfolio variance: w_i (S w)_i = w'S w / n.
Solved through the convex problem (Spinu 2013; Maillard, Roncalli and Teiletche 2010)

    min  1/2 y' S y - (1/n) sum(log y_i),   y > 0,    w = y / sum(y)

on the same Ledoit-Wolf covariance as the other two. It needs no return estimate, has a
unique long-only solution, and for two assets gives weights proportional to 1/volatility.
It sits between equal weight (equal capital) and minimum variance (least total risk). No
weight cap and no turnover penalty: a cap would break the equal contributions, and the
solution moves only as fast as the covariance, so the no-trade band is enough. The only
tuned parameter is the look-back.

## Fourth strategy: Black-Litterman

Max-Sharpe and 1/N tied on the Nordic and US universe: the momentum estimates are too
noisy to beat simply holding everything. Black-Litterman (1992) starts from a portfolio
you trust and moves away from it only as far as the views are believed.

- **Prior:** the returns under which 1/N is the mean-variance optimum, pi = delta * S * 1/N
  with delta = 2.5. The textbook prior uses market-cap weights; there is no point-in-time
  market-cap history here, and 1/N is the portfolio to beat.
- **Views:** 12-1 momentum, one view per stock (P = I), unshrunk, because the model does the
  shrinking. Uncertainty Omega = diag(tau * S) / `view_confidence`, tau = 0.05
  (He and Litterman 1999). For uncorrelated stocks the posterior is simply
  (pi + c * q) / (1 + c): c = 1 goes halfway from the prior to the view.
- **Portfolio:** mean-variance on the posterior mean and covariance, the same 10 % cap and
  turnover penalty as max-Sharpe. The risk aversion is delta / (1 + tau), so that with
  `view_confidence: 0` the result is exactly 1/N.

`view_confidence` is the dial between 1/N (0) and a momentum portfolio (large values);
both configs tune it over 0.1, 0.5 and 2.0.

## Trading cost and the turnover penalty

The engine charges `cost_bps` per side on traded value (10 bps = 0.1 % by default). The
same number feeds each optimizer's penalty, so the model knows what trading costs:

    lambda = trading_cost * 252 / holding_days

A trade costs `trading_cost` once; spread over the days you expect to hold the result, it
is an annual drag in the same units as expected return and variance. Set
`turnover_penalty` in a strategy block to override lambda directly.

| Strategy | holding_days | lambda at 0.1 % | Why |
|---|---|---|---|
| min_variance | 63 | 0.004 | The covariance moves slowly; a quarter's holding is a fair horizon |
| max_sharpe | 1 | 0.252 | Re-decided daily, and the momentum estimate moves 2 to 3 %/yr a day on noise alone. With 63 days, turnover hit about 600 %/yr on synthetic data |

## Second strategy: maximum Sharpe ratio

Expected returns are 12-1 momentum (mean daily return over the window, skipping the last
21 days), shrunk halfway toward the cross-sectional average. Two convex steps:

1. Tangency portfolio through the homogenised QP (y = kappa * w):
   `min y' S y  s.t.  mu' y = 1, sum(y) = kappa, 0 <= y <= 0.25 kappa`.
2. Mean-variance utility with the risk aversion gamma = mu'w* / w*'S w* at which utility
   peaks at that tangency portfolio, minus the turnover penalty. With lambda = 0 this
   returns the tangency portfolio; the quadratic term keeps weights moving smoothly
   when mu changes.

If no allowed portfolio has an expected return above the risk-free rate (0), there is no
long-only tangency portfolio and it falls back to minimum variance.

Expect max Sharpe to look worse than minimum variance out of sample more often than not:
it depends on the return estimate, which is the noisiest input in the whole model.

## Universes

| Config | Universe | Hindsight |
|---|---|---|
| `configs/min_variance_us10.yaml` | 10 mega caps picked by hand | Some: picked in 2026 from names known to have stayed large |
| `configs/top30_2014.yaml` | The 30 largest S&P 500 companies by market cap on 31 Dec 2014, fixed for the whole test | Little: the list is a rule applied on the start date, with sources in the file |

| `configs/nordic_us_2014.yaml` | The largest Nordic companies (about USD 20 B and up) plus the US top 30, end of 2014, valued in SEK | Little, but four Nordic market caps are not sourced (see the file) |

Run them with `python -m algo run configs/<name>.yaml`.

### Nordic and US in SEK

- **Currency.** `base_currency: SEK` converts every price with Yahoo's daily `XXXSEK=X` rate
  (the same store finance_hub uses), so a US stock's return includes the USD/SEK move, as it
  does for a Swedish investor. The last known rate stands on a day without one.
- **Calendars.** The panel uses every day any market traded; a stock on a local holiday keeps
  its last price (up to 5 days). A ticker whose history starts more than 10 days after the
  start date is refused, so a renamed ticker can't silently shorten the test.
- **Closing times.** Stockholm closes at 17:30 CET, New York at 22:00, so daily returns understate
  how the markets move together. `return_freq: weekly` estimates the covariance from Friday-to-Friday
  returns (the expected returns of max Sharpe still use daily data: a lag doesn't bias a mean).
- **Costs.** `fx_fee_bps` is added to `cost_bps` on every buy and sell of a non-SEK stock. The
  optimizers' turnover penalty uses the average cost across the universe.

**Exits.** A ticker whose prices stop before the end (delisted, acquired) is sold at its
last price on the next day and dropped from what the strategy sees. Keeping leavers in the
universe is what removes survivorship bias. All 30 names from 2014 still trade today, so
this matters for older start dates and wider universes more than for this one.

**Large one-day moves.** Every report lists days where a stock moved more than 25 %. Yahoo
does not always adjust for spin-offs (GE in 2023 and 2024, AT&T's WarnerMedia in 2022), and
an unadjusted spin-off shows up as a loss the holder never had. Check any listed day against
the company's history before trusting a result.

### A universe picked today (`drop_unusable: true`)

A fixed historical universe should fail loudly when a ticker is missing or starts late,
so by default it does. For a list chosen today, such as your current holdings, recent
listings are expected: with `drop_unusable: true` they are left out and the report lists
them ("Left out (n, ...)"). Keep such a config under `data/` (gitignored) when it lists
real holdings, and read its results as a comparison between strategies on the same names:
the names themselves were picked with hindsight.

## How often to rebalance? (`python -m algo rebalance <config>`)

Runs 1/N and each strategy in the config with new targets every 1, 5, 21, 63, 126 and 252
trading days (daily to yearly), at the config's no-trade band, and reports return, risk,
turnover, costs per year, trading days per year and the Sharpe gap to the daily run (paired
bootstrap). Two levers:

- **interval** (`decide_every`): calendar rebalancing.
- **band**: on a decision day, trade only if some weight is more than the band from target.
  Daily decisions with a wide band is threshold rebalancing.

Change either with `rebalance_test: {intervals: [...], bands: [...], strategies: [...]}`.
Strategies with a turnover penalty get `holding_days` = the interval, so the penalty spreads
the cost over the time a decision actually stands. This makes the penalty lighter for long
intervals, so monthly max-Sharpe can trade more per decision than daily.

## Walk-forward tuning

    python -m algo tune configs/top30_2014.yaml

Tunes the look-back and the cost horizon (`holding_days`) of each strategy without
peeking. For each test year from `first_test_year` on, every parameter set in the
config's `tuning.grids` is scored on all earlier years (Sharpe of daily net returns), and
the winner trades that year. The test years are stitched into one out-of-sample path.
A change of parameters between years pays the cost of moving from one set's holdings to
the other's.

The report compares, on the test years only:

| Column | Meaning |
|---|---|
| `<strategy>_wf` | Walk-forward: parameters picked on the past only. The honest number |
| `<strategy>_cfg` | The config's own settings, never tuned |
| `<strategy>_best` | The single parameter set that did best on the test years themselves. Not tradable: the gap to `_wf` is how much in-sample tuning flatters a backtest |
| benchmarks | Equal weight and SPY over the same years |

plus the parameters chosen for each year and their training Sharpe. Each grid point is
simulated once over the whole period and the folds slice it, so the 9 + 9 grid for 30
stocks takes 10 to 15 minutes.

## Does the signal predict anything? (`python -m algo signal <config>`)

Max-Sharpe and Black-Litterman both rest on 12-1 momentum as their return estimate. This
command tests the signal on its own, with no optimizer or costs in between. At every
month end it scores each stock and compares the score with the stock's next-month return:

- **mean IC:** the average rank correlation between score and next-month return. 0 means
  no information; 0.02 to 0.05 is typical for a usable signal in a broad universe.
- **IC t / spread t:** |t| above about 2 is unlikely to be luck (about 100 months).
- **top-bottom /yr:** the top third by score minus the bottom third, annualised, before costs.

It tests 12-1 and 6-1 momentum and the 1-month return (short-term reversal), over the
whole period and before/after `tuning.first_test_year`, plus a by-year table. Set
other signals with `signal_test: {signals: [[lookback_days, skip_days], ...]}`.

### Quality (US stocks, SEC filings)

`python -m algo fundamentals <config>` downloads each US company's 10-K figures from SEC
(XBRL company facts, free, back to about 2009) into `data/algo/fundamentals/`. SEC asks
automated clients to identify themselves, so first set, in PowerShell:

    $env:SEC_USER_AGENT = "Your Name your@email"

After that, `signal` adds quality rows for every stock with figures: a composite and its
five parts, each ranked across stocks every month (higher = better):

| Part | Measure |
|---|---|
| gross_profitability | gross profit / assets (Novy-Marx 2013); none for banks |
| roa | net income / assets |
| roe | net income / equity, none when equity is 0 or negative |
| low_accruals | -(net income - operating cash flow) / assets (Sloan 1996) |
| low_leverage | -liabilities / assets |

The composite is the average rank over the parts a stock has (at least 3). Each figure is
used from the day after its 10-K was filed, the first-filed value is kept when a later
report restates it, and a fiscal year older than 18 months is dropped. Non-US companies
file no 10-K, so the Nordic names have no quality score; `configs/top30_2014.yaml` is the
universe to test it on. A delisted company missing from SEC's current ticker list can be
added with `fundamentals: {cik: {TICKER: 12345}}` in the config.

## Valuation bands for a watchlist (`python -m algo valuation <watchlist> [--backtest]`)

Design doc: [Valuation-band alerts for watchlist stocks](https://claude.ai/artifact/1BPY3BfCLTuyD2iiUEeCMr).
For a few businesses you know, it shows where today's P/E (or P/B) sits in that stock's own
last five years, and the prices at which it would be cheap (below the 20th percentile) or rich
(above the 80th). EPS changes only on report days, so those two prices hold until the next
report and can be set as broker price alerts.

Setup: copy `configs/valuation/watchlist_example.yaml` and `eps_template.csv` to
`data/algo/valuation/` (kept out of git) and fill in the EPS file: one row per quarter with
its report date, or full years (`months: 12`) for older history. Each figure counts from its
report date; a restatement is a new row with a later report date.

- **Trailing band only.** The percentile uses the last `window_years` of daily multiples, never
  the whole sample, so the backtest can't see the future range.
- **Value-trap flag.** A cheap reading with TTM EPS down more than 10 % on a year earlier is
  flagged: the market may be right about falling earnings.
- **Backtest.** Each stock has a 1/N sleeve: in below p20, out above p80, unchanged in between
  (hysteresis), idle cash at 0 %. Compared with holding the same stocks at 1/N, with the
  bootstrap Sharpe test, time in market and round trips, and next-12-month returns by zone.
  With a handful of stocks and a few cycles each, it checks that the rule behaves, it can't
  prove an edge.

## Is a Sharpe gap real? (`algo/significance.py`)

Both `run` and `tune` end with a table that tests each strategy's Sharpe ratio against
equal weight (set another with `significance: {benchmark: <name>}`; `n_boot`, `block_days`
and `seed` can be set there too). It is a paired stationary block bootstrap
(Politis and Romano 1994, used for Sharpe gaps by Ledoit and Wolf 2008):

- **Paired:** both return series are resampled on the same days. Strategies holding the
  same stocks move together, so the gap between them is far less uncertain than either
  Sharpe ratio alone (about plus or minus 0.3 over 9 years).
- **Blocks of about 21 days with random length** keep volatility clustering, which
  resampling single days would break.
- **p-value:** the chance of a gap at least this large if the true Sharpe ratios were
  equal, two-sided. Below 0.05 the verdict is "better" or "worse".

In `tune` only the tradable paths are tested (`_wf` columns and benchmarks): `_best` is chosen
on the very years it is tested on, and `_cfg` is one point of the `_wf` grid. Fewer tests also
means fewer lucky passes; with many strategies in one table, about one in 20 can pass by luck.

## Next steps

1. CVaR (LP) and robust mean-variance (SOCP).
2. A local page to compare saved runs.

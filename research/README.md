# Historical research

This experiment never writes trading plans, changes routes or submits orders. Run from the repository root with paper credentials and SEC contact configured. Use a separate folder for each dataset. Allow several minutes and several hundred MB for the example download. Control BLAS thread counts on small machines.

```bash
set -a
source ~/.config/quant-paper.env
set +a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python history_inputs.py &&
.venv/bin/python historical.py runtime/historical_sample --months 42
```

## Scope

The illustrative panel has 75 current constituents with long available histories, selected from the beginning of an alphabetic list with up to seven per sector and issuer deduplication, plus former constituents AAL, AAP, ALK, BWA and ATVI. Membership dates come from [Farrell Aultman's index intervals](https://github.com/fja05680/sp500) under the accompanying MIT license. Static sectors and current identifiers introduce selection and classification bias. Results cannot validate the full US universe. Refreshing revised data can change results.

Alpaca monthly closes use all adjustments for returns and raw levels for ratios. [SEC Company Facts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) are filtered by filing date with a one-day reporting lag before the signal month. Inspect audit.csv for accessions, inputs and rejected ratios. A later filing cannot supply an earlier signal. This is a reconstruction from current filings data. Check split consistency of reported EPS, amendments, sector history and ticker reuse before relying on it.

[ATVI merger](https://www.sec.gov/Archives/edgar/data/718877/000110465923108985/tm2328253d1_8k.htm) proceeds use $95 per share in October 2023. Delayed allocations after closing earn zero with conservative turnover charges. Index removals alone do not imply a loss. No silent redistribution on missing outcomes.

## Bring a broader history

Run `python historical.py FOLDER --months 60` with at least 149 consecutive month-end closes. Use stable security identifiers across all files and verify source changes before joining. The loader requires one security per issuer per signal. Split sector or membership changes into nonoverlapping intervals.

- members.csv has symbol,cik,sector,start,end. Start must precede the signal month and end must be blank or on or after its first day. Include dead names.
- adjusted.csv and raw.csv have a YYYY-MM first column and one column per security. Include SPY in adjusted.csv. Put original SEC documents in sec/CIK.json using integer filenames.
- eligibility.csv has signal,symbol,asof,close,adv20,market_cap,tradable for every member. Use YYYY-MM signals, prior month-end asof dates, raw dollar close, 20-session mean dollar volume, dollar capitalization and 0/1 tradability. Pre-screen common stocks and exchanges upstream. Thresholds are $5, $5M and $300M. Absence switches to membership-only diagnostic mode.
- exits.csv optionally supplies end,symbol,total_return as exact monthly decimal overrides including distributions and exit proceeds. Resolve untradable entries and subsequent cash periods explicitly. Missing held exits or incomplete model evaluation outcomes stop the replay.

## Timing and interpretation

At signal month t the model uses features through t−1. Freeze selections before entry at the t+1 close and measure to t+2. Monthly turnover includes initial purchases and drift, charged at 10 basis points per dollar traded. SPY buys once. Holdings and returns are hypothetical. Monthly closes miss intramonth drawdowns.

Read holdings.csv, returns.csv, metrics.csv and models.csv. Ratios use a zero risk-free rate. Sharpe uses monthly sample standard deviation, Sortino uses downside RMS, and alpha is 12 times the monthly single-factor regression intercept against SPY. Excess CAGR is the percentage-point difference in geometric growth. Model IC is Spearman correlation against the held month's outcome. Spread compares upper and lower prediction quintiles. The aligned challenger trains on i+2 labels with a matching embargo. Neither model is promoted automatically. Require independent validation on additional dates and issuers before changing production. risk.json suppresses five-year stress estimates below 60 months.

## Expanded research

Run `bash deploy/replay.sh` from the checkout on Lightsail. This starts a separate user service with a 2 GiB memory pressure threshold and 2600 MiB limit. Schedule away from preparation on small hosts. Inspect `journalctl --user -u quant-history.service -n 32 --no-pager` for completion. For foreground execution with credentials exported, use the commands below.

```bash
.venv/bin/python history_inputs.py --expanded &&
.venv/bin/python historical.py runtime/historical_expanded --months 42
```

The 124-issuer experiment adds four names per sector from the same long-history survivors with membership starting before 2023. The same membership license applies. This is a sensitivity check with static sectors and limited exits, not independent validation. The 42 monthly outcomes span June 2023 through November 2026.

The downloader batches daily unadjusted bars by eight securities plus SPY. It requires positive volume and prices across the final 20 SPY sessions before the signal month. Dollar volume uses volume times VWAP. Capitalization uses the last raw close times available SEC shares under the discovery rules. Missing, stale or ambiguous shares block eligibility. Check eligibility.csv for the reason and accession. Share counts can lag corporate actions. Historical trading activity cannot prove that the broker allowed a particular trade. To require independent status, supply runtime/historical_expanded/broker_history.csv before download with unique asof,symbol,tradable entries (last prior session date, ticker and 0 or 1) for every membership observation. Missing flags stop the run.

Low volatility ranks 12-month realized volatility ascending. Reversal ranks prior-month returns ascending. Each holds 20 equal positions with the existing sector cap. Adaptive scales the ensemble toward 12% annualized volatility based on 12 lagged monthly returns, with no leverage. When SPY closes below its ten-month simple average, exposure is capped at 50%. Cash earns zero. Check returns.csv for regime and exposure. No signals are routed to execution.

significance.csv reports two-sided approximate normal tests of annualized arithmetic mean excess return versus SPY and annualized market regression intercept. Both use Newey-West standard errors with three lags and a finite sample adjustment. Intervals are pointwise 95%. Holm-adjusted p-values cover all 14 comparisons in this run. They do not correct for prior experiments or selection bias. A short window gives limited statistical power. The committed expanded metrics and significance files are diagnostics only.

## Validation and monitoring

Run `bash deploy/validate.sh` on Lightsail. The temporary user service limits memory to 2600M and uses one numerical thread. Run separately from preparation on small hosts. Use `journalctl --user -u quant-validation.service -n 32 --no-pager`. Locally, `python validation.py` runs industries only. Add `--index` with paper data credentials for stocks. Cached inputs and hashes live under runtime/validation. Vendor revisions may change results.

* Industry tests use [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 49 value-weighted industry portfolios and the US market including RF. Apply existing agent rules with a rolling 60-month training sample, a lagged signal and 10 basis points per dollar traded against a frictionless market. Both windows restart from cash. 1980–99 is a retrospective time split. 2006–25 overlaps prior research. Neither establishes future stock performance. Newey-West tests use three lags and Holm adjustment over six tests per window. No adjusted p-value falls below .05.
* Stock tests use the Aultman intervals cited above (630 intervals, 628 tickers), with Alpaca adjusted monthly SIP bars. For each holding month from March 2021 through November 2026 use membership just before the prior month starts and 13 closes through the preceding month. Rank 20 equal positions by 11-month momentum, low volatility or one-month reversal. Enter at prior month close. Charge 10 bps on drift-adjusted turnover including initial purchases, with zero risk-free rate in stock metrics. SPY pays entry cost once.
* Audit index_picks.csv and coverage_gaps.csv. The reference run excludes 231 ticker-months with incomplete lookbacks. Missing prices and removals during entry or holding require review even with a partial monthly bar. Unknown holdings invalidate that month and subsequent turnover until drift can be computed. Only complete strategies receive strict metrics. The other scenarios assume total loss or flat return for every unresolved holding. Neither represents a verified exit or a statistical bound.
* Provide independently verified index_exits.csv in runtime/validation with month (YYYY-MM holding month), symbol, total_return (decimal including proceeds), source. Verify trading eligibility separately before overriding any missing entry. Ticker reuse, delistings, liquidity, historical eligibility and non-index stocks still require permanent identifiers and comprehensive point-in-time data. Keep this run isolated from routing.
* Existing quant-monitor.timer refreshes runtime/dashboard.html and dashboard.txt every five minutes when enabled. Read with `cat runtime/dashboard.txt`. Keep both private. Check the UTC timestamp for missed runs. Daily balances retain 730 observations and include transfers. Forward returns use previously frozen simulated cohorts, separate from paper balances. Missing marks suppress compounded totals. Reserve future cohorts for prospective evaluation and record rule changes separately.

### Reconciliation run

The Lightsail launcher now adds `--repair`. For missing lookbacks retry adjusted SIP months in batches of eight. Require two overlapping closes and agreement within $0.011 on every shared month. Never overwrite original prices or invent pre-listing history. See index_backfills.csv and index_reconciled.csv. For flagged holdings compare both adjusted monthly closes to positive-volume daily bars on the final observed SPY sessions. index_audit.csv lists matches and review cases. This cross-check uses the same vendor and cannot certify issuer identity or settlement proceeds. Missing entries, partial bars and unmatched exits still require independent evidence. The checked-in index metrics remain the original baseline.

After validation the launcher initializes a missing private dashboard and requests one monitor refresh. To enable periodic monitoring run `systemctl --user enable --now quant-monitor.timer`. For an immediate refresh run `systemctl --user start quant@monitor.service`. Check timestamps and errors with `journalctl --user -u quant@monitor.service -n 10 --no-pager`. No order timer is required.

## Eight-phase research run

After updating main, run `bash deploy/prepare.sh` to refresh the operational plan before preview or tick. The script checks for active paper jobs. Respect this check and reconcile pending orders before migrating. Older plans trigger REPREPARE_REQUIRED. Previously frozen cohorts remain immutable. Newly prepared ML forecasts remain in shadow and ensemble remains quarantined.

Run `bash deploy/lab.sh` separately after preparation finishes. Inspect `journalctl --user -u quant-lab.service -n 25 --no-pager`. The bounded worker uses the existing expanded sample or downloads it if eligibility is absent. Keep it separate from history generation. Results go to runtime/historical_expanded/lab. No order submission, automatic promotion or model API calls occur in this job.

1. At signal month t, predictors stop at t−1. Entry is the close of t+1 and the target is the return through t+2. Training labels stop at t−1. Diagnostics use realized targets through t. The old horizon is retained for historical comparison. Legacy forward cohorts are excluded for ML and ensemble. The separate index review queue still needs documented exit proceeds. Do not mix it with the expanded panel.
2. The library tests 54 ranked features. Seven price families over seven windows plus earnings yield, ROE, negative leverage, dollar volume and negative market cap. The trend adjustment uses sectors as an industry proxy. Require 25 prior closes, usable SEC data and the historical eligibility screen. Inspect coverage.csv.
3. signals.csv records monthly rank correlations and top-minus-bottom quintile spreads. summary.csv contains descriptive averages only. The omit variants measure changes when removing each family from the buffered portfolio. inference.csv uses paired HAC tests and Holm correction across strategy tests. The 54 feature summaries remain exploratory.
4. Compare a fresh top 20 with retention through rank 35, capped at five names per sector. Optimized weights use the same buffered selections with shrinkage covariance, variance penalty 3, turnover penalty 10 bps, 2–8% weights and 25% sector limits. Charge 10 bps per dollar traded on drift-adjusted positions and stress at 20 bps. No leverage. SPY is bought once.
5. Optional sections.csv requires cik,symbol,form,fiscal_quarter,section,accession,available,text. Supply plain text from comparable SEC sections with actual public availability timestamps. Company Facts lacks narrative sections. Run `python disclosures.py runtime/historical_expanded 2026-11` to compare the two latest same-quarter sections public before November 2026, 300–430 days apart. This is a sentence-set comparison, sensitive to formatting. Verify the source filings.
6. regimes.csv groups monthly active results by SPY versus its 10-month moving average and six-month versus 24-month volatility. The defensive variant blends in low volatility below the average. Check cell counts before interpretation.
7. Only the explicit disclosures.py --ai flag sends up to five changed-section excerpts and identifiers to the configured model for three independent reviews. Requires OPENAI_API_KEY and RESEARCH_MODEL and may incur API costs. Use public filings only. Treat outputs as unverified commentary, excluded from all scoring.
8. execution_lab.py uses raw daily SPY bars, nonoverlapping five-session simulated $20k buys, a chronological 70/30 split and a fixed seed. Tabular Q-learning sees remaining lots, session, previous close vs VWAP and volume bucket. Compare shortfall from prior close against equal slices and immediate first-session VWAP. Spread and impact are hypothetical. Daily VWAP is an execution proxy. Raw prices omit distributions. This does not establish achievable fills or performance for individual stocks.

The 42-month panel is a reused development sample with selection bias, activity proxies and static sector labels. Reserve independent future cohorts for evaluation.

Reference aggregate outputs under research/lab use the local expanded sample, June 2023 through November 2026. Vendor snapshots can differ.

## Forward evidence study

Run `bash deploy/research.sh` on the configured paper host. Follow
`journalctl --user -u quant-research.service -n 35 --no-pager`.
Reuses the expanded historical audit. Regenerate historical.py after changing inputs.
The worker never submits orders. The next normal monitor refreshes the review count.

* `runtime/historical_expanded/lab/attribution.csv` records monthly Spearman correlations for aligned models, single-feature retraining and annual SEC signals. The checked-in summary uses 42 exploratory months on the expanded sample. Different coverage and multiple comparisons preclude declaring a winner. Optional estimates.csv requires symbol,period,asof,eps with original UTC vintage and fiscal end. Compare observations within seven days and 30–45 days before cutoff for the same period.
* `runtime/validation/index_events.csv` lists modeled exceptions with issuer sources. Raw Alpaca SIP prior month-end entries and successor month-end marks use the event terms in events.py. Assume fractional shares, cash settlement, 10 bp successor liquidation and zero yield on failed entries. FRC requires a verified May 2023 OTC mark. Sensitivity scenarios are hypothetical.
* The EDGAR pilot takes the first 12 distinct member CIKs, compares prior-year sections available before November 2026 and writes under lab/edgar. Verify extracted text against the linked filings. Missing headings and oversized documents can limit coverage. No language model is called.

### Locked hypothesis

From January 2027, normal preparation through day 24 records the first eligible monthly sample under runtime/fcf_study. No retroactive enrollment. Rank operating cash flow less absolute PP&E purchases divided by assets against an equal rank blend of ROE and earnings yield on the same eligible firms. Each selects 20 equal weights with at most five per sector. Compare both with SPY from entry month-end through next month-end, charging 10 bp each side to all three as independent round trips. Missing marks leave the cohort pending. Monthly adjusted closes are proxies and ticker changes require review. Review after 12 consecutive complete cohorts for positive mean paired net excess against both controls. This is an interim diagnostic only. No automatic promotion or trading changes.

[Equity alpha research lab and baseline results](alpha/README.md)

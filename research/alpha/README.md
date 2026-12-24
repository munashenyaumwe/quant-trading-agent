# Equity research lab

Run `bash deploy/alpha.sh` after the historical expansion. Inspect
`journalctl --user -u quant-alpha.service -n 30 --no-pager`.
The worker evaluates cached inputs, gathers historical filings, then re-evaluates with disclosure changes. Repeated runs reuse existing data and completed experiments. Review the printed study paths under runtime/historical_expanded/studies. A completed run has complete.json with code and input hashes, missing sources and promotion disabled. Use the same Python environment to reproduce results. Never interpret partial directories as completed trials.

## Research design

1. Annual SEC income, profitability, capital allocation, financial position and growth ratios use facts filed before the day preceding the signal month. No backfilling missing capex as zero. Quarterly surprise divides year-over-year net income change by the prior eight changes' sample standard deviation. Missing Q4 uses annual less nine months with matching fiscal start. This accounting proxy differs from analyst EPS surprise. Check coverage.csv for missing tags. Rank IC compares available names with forward returns at 1, 3, 6 and 12 months, carrying exit proceeds as cash. Overlapping windows are descriptive. Review correlations.csv and factor_tests.csv before drawing conclusions.
2. EDGAR covers eligible issuers in audit.csv using recent submissions, comparable prior-year 10-K and 10-Q sections and UTC acceptance timestamps. changes.csv is generated. Latest section change within 180 days enters models. Check lab/edgar/coverage.csv for limited histories, parser omissions and errors. Text differences measure novelty, not sentiment. Retries reuse cached accessions. No paid AI calls.
3. Expanding monthly Elastic Net and LightGBM ranking models predict relative ranks. Missing features receive median rank. Inner selection uses four rolling validation months, two purged labels, and freezes hyperparameters before the final 12 signals. Models refit only on outcomes already observed. Flat forecasts stay in zero-yield cash. The final slice is a historical diagnostic because this sample has already informed research decisions.
4. Signals at t enter at t+1 close and exit at t+2. Compare 20-name portfolios with SPY, using drifted weights and 10/20/30 bp per dollar traded. Costs at common start reflect initial purchases. No terminal sale. Quality averages ROE, operating cash flow/assets and income/assets. Blend averages quality, earnings yield, momentum and inverse volatility ranks. Buffer adds ten percentile points to incumbents. Defensive halves exposure below the lagged ten-month SPY average. Optimized uses shrinkage covariance and 2–8% bounds. Most strategies cap sectors at five stocks. Free removes the cap. Within ranks by sector. Neutral matches eligible equal-weight sector exposures, which can concentrate single names. Matched restricts quality to FCF coverage. See holdings.csv for gross contributions and regimes.csv for conditional results.
5. Common returns feed three-lag Newey–West SPY regressions and paired means with Holm correction. Zero risk-free rate. Factor tests apply separate Holm correction with lag max(3,horizon−1). Deflated Sharpe probabilities use monthly active returns and the observed strategy count as independent trials. PBO is the fraction of six-block symmetric splits whose winning active Sharpe ranks in the bottom half out of sample. Both are approximate within-run diagnostics, excluding earlier research trials. The small sample, overlapping labels and correlated strategies limit inference.

## Optional inputs

Place CSVs under runtime/historical_expanded before running. Use UTC timestamps, original published values and historical symbol mappings. No current consensus substitutions.

- estimates.csv — symbol,period,asof,eps. Fiscal end and estimate vintage. Compares fresh and month-old estimates.
- insiders.csv — symbol,event_id,available,transaction,signed_usd. Unique open-market transaction IDs with filing publication time, trade date, positive buys and negative sales. Net signed dollars over 90 days.
- factors.csv — month,RF,Mkt-RF,SMB,HML,RMW,CMA,Mom. Monthly decimal returns for the realized holding months. Outputs descriptive exposures and monthly intercepts.

## Local baseline

Checked-in aggregate results use the 124-name historical sample, activity proxies, 42 signal months and 26 common return months ending November 2026. No expanded narrative, insider, consensus or external factor data were available locally. No portfolio passes corrected significance. The inverse equity-growth association at 12 months is exploratory given only 31 overlapping observations. Elastic Net held cash in 20 comparison months.

From January 2027 the regular prepare job additionally freezes an earnings-yield shadow portfolio on the existing FCF study's universe through day 24. Its narrower universe and 10 bp per side monthly round trips differ from the historical value test. See runtime/alpha_shadow/paired.csv. Missing marks stay pending. This study never submits orders or alters the FCF experiment or routes.

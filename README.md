# Quant research prototype
Use Python 3.11 or 3.12 from this directory.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest
    python agent.py --csv demo.csv --out demo_results
    python agent.py --out historical

The first run uses synthetic data. The second downloads and caches Kenneth French's 49 industry portfolios from https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip . For a manual download, pass --cache /path/to/file.zip. The included results directory records the original run. Source revisions may change the figures. The original archive hash is in results/source.sha256. No broker, API keys, live quotes, LLM or scheduler.

## Trace one decision
1. french reads value-weighted monthly percentage returns and converts to decimals, Jan 2000 through Oct 2026. For --csv provide YYYY-MM then one decimal monthly total return per asset (0.02 means 2%). See demo.csv. Use trusted headers. Missing data fail closed. Never drop delisted securities to force a complete panel.
2. features ranks trailing 3, 6 and 11 month returns, 12 month volatility and last monthly return across assets. At February close, the newest feature input is January. The momentum baseline uses the 11 months ending in January.
3. weights fits a pooled ridge regression with penalty 10 on 60 monthly cross sections. Target is next month return minus the same month's universe mean. February decisions train through January realized labels and predict March. Score is for ranking only. Each selected asset gets 5%. Ties follow column order.
4. run rebalances at month end. Both sales and purchases incur --bps 10 per dollar traded, including initial purchases. Costs are approximated as a portfolio haircut before returns. Positions drift with returns. No final liquidation cost, taxes, spreads beyond assumed cost, or market impact model.
5. monthly.csv gives net returns and total absolute traded weight. summary.csv uses geometric annual return, annualized monthly sample volatility and worst month-end drawdown. paper_targets.csv gives a hypothetical final rebalance, including drifted prior weights, weight changes and illustrative targets scaled to a fresh $20,000. These are historical industries, not orders. The equal benchmark rebalances all 49 monthly.

## Before individual stocks
Replace the rectangular input with a dated eligibility mask, delisting proceeds, permanent identifiers and point-in-time membership. Test entries and exits. Add a broad total-return benchmark, then compare 20-stock momentum and ridge under identical constraints. Freeze the model before evaluating a new holdout. Keep paper execution separate and reconcile positions before creating orders. This retrospective walk-forward exercise has no independent holdout and cannot establish future profitability.

## Five-strategy paper platform

Python 3.12, requirements.txt, then run the full offline checks:

    python -m unittest -v
    python -m unittest test_platform.Platform.test_flow

The second command simulates an initial 100,000 USD portfolio, including fills and reconciliation. It uses generated inputs and a fake broker. No API keys needed. The earlier agent.py remains a separate historical comparison.

### Research workflow

Create an ignored runtime directory. Supply runtime/facts.csv with symbol,available,sector,earnings_yield,roe,leverage. Use one row per public filing version, UTC public availability timestamps, consistent ratios and sector labels. Use common stocks only, excluding SPY. The latest row before the final price month must be within 180 days. Use original as-reported values. Filing extraction and delisting history remain external dependencies.

Supply runtime/prices.csv with month (YYYY-MM) and one adjusted monthly close column per stock plus SPY. Require 88+ complete consecutive months, ending last completed month. Alternatively python market_data.py fetches 120 SIP months for the facts universe and SPY using APCA_PAPER_KEY and APCA_PAPER_SECRET from the environment. Missing histories halt the download. Never commit credentials. The ChatGPT connection does not supply environment variables.

    python platform_cli.py plan

Inspect runtime/plan.csv, scores.csv and monitor.json. Each strategy has 20,000 virtual dollars. Momentum, tree/ridge rank average and fundamental/momentum portfolios hold 20 equal positions each. The ensemble combines all three ranks and minimizes shrinkage variance with a score tilt (2–8% positions, 25% sector target before cent rounding). SPY is a separate benchmark. Sector selection caps each sector at five holdings. The latest month is excluded from forecasts. Rank IC measures monthly cross-sectional Spearman correlation against subsequent returns over 12 historical forecasts. Negative three-month mean IC flags a model. Stress estimates use 10,000 five-year paths resampled from the same 60 monthly portfolio returns, ignoring changing exposures and serial correlation. These are scenario diagnostics, not out-of-sample forecasts.

Optional python platform_cli.py research sends eligible symbol,source,excerpt fields from runtime/notes.csv (also requires available) to OpenAI via OPENAI_API_KEY and RESEARCH_MODEL. Use only approved public excerpts. Bull and bear reports are advisory, never inputs to orders. Historical LLM knowledge contamination remains possible.

### Isolated paper account only

The explicit command python platform_cli.py submit-paper requests simulated trades for the entire $100,000 test budget. Review inputs and plan first. Alerts or a fifth-percentile maximum drawdown below −60% block dispatch. These thresholds are experimental. The account must be empty and funded, trading open and the plan unchanged. No margin, short sales, live endpoint or auto-rebalance. Overlapping symbols are aggregated. Each intent is committed to runtime/orders.sqlite before submission. Preserve this database. A timeout or rejection can leave a partially submitted batch. Do not resend or clear the ledger. Inspect order IDs in Alpaca and reconcile manually before any recovery.

    python platform_cli.py reconcile

Run after submission and again after fills. The command writes runtime/fills.csv, allocates cumulative quantities and unrealized P&L pro rata and exits nonzero for unresolved orders or discrepancies. Snapshot races may require another read. No realized P&L, dividends, sells, continuous alerts, automatic repair or scheduler yet. This is a supervised sandbox pilot. Broker and LLM integrations require external validation.

For scheduled multi-month paper operation, see [OPERATIONS.md](OPERATIONS.md). Use a separate empty account and ledger from the initial deployment example.

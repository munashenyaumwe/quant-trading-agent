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

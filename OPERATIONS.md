# Recurring paper portfolio

Run from the repository root with Python 3.12, the virtual environment and dependencies in README. Use a dedicated, empty Alpaca paper account with at least 100,000 virtual USD and a persistent local disk. Never mix this workflow with the legacy submit-paper ledger, manual orders or another worker. No live trading endpoint is supported.

## Setup and supervised checks

1. The monthly worker now discovers securities automatically. runtime/universe.csv is generated output. Do not copy the pilot into it. Back up runtime before migration.
2. Provide APCA_PAPER_KEY, APCA_PAPER_SECRET and SEC_USER_AGENT (application name and real contact email) via process environment. Never commit credentials. The connector and the Python process have independent credentials.
3. Run python operations.py monitor for a read-only broker check. Run python operations.py prepare to download up to 120 adjusted SIP monthly bars and recent unadjusted daily bars, archive EDGAR Company Facts and compute the five strategies. Review runtime/monitor.json, plan.csv, scores.csv and facts.csv. Run python audit_facts.py to replay the archived ratios. Run python operations.py preview during trading hours for a non-submitting delta preview. It omits anticipated sale proceeds.
4. Optional python operations.py verify-ai sends synthetic evidence to the two advisory roles using OPENAI_API_KEY and RESEARCH_MODEL. This can incur API charges. It checks response parsing, not investment accuracy. Keep these credentials separate from the scheduled broker process.
5. Only python operations.py tick-paper can submit orders in this workflow. Repeated ticks advance sell, buy and done phases using runtime/cycles.sqlite. No orders on closed markets. Net overlapping targets, cap deployed capital at the lesser of equity and 100,000 USD, skip sub-dollar adjustments except full exits, sell by fractional quantity and buy by dollar value. Re-read cash after sales. Partial fills pause progression. Actual fills, slippage and rounding can deviate from targets. Monitoring reconciles aggregate quantities. The recurring ledger does not attribute realized gains or dividends to sleeves.

## Data limits

SEC source https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json uses public filed date plus one calendar day, strictly before the signal month. Select facts by accession, not fiscal year labels. Trailing net income and diluted EPS use annual plus current year-to-date minus prior comparable year-to-date. ROE uses ending equity and leverage uses assets over equity. Yield uses prior month unadjusted price. EPS aggregation can be distorted by share changes or splits. Filing amendments, fiscal-year changes, custom tags, IFRS, dual classes and nonpositive equity need independent review. Missing inputs halt the whole build. A replay verifies the cached snapshot, not the issuer's accounting or independence of the source. IEX coverage may be incomplete. The data set is not survivorship-free.

## User timers on Linux

Place the checkout at ~/quant-trading-agent with .venv, configure ~/.config/quant-paper.env with mode 600, and use an always-running user systemd manager. The service uses flock. Keep runtime private. After the supervised checks:

    mkdir -p ~/.config/systemd/user runtime
    cp deploy/quant* ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now quant-monitor.timer quant-prepare.timer
    systemctl --user list-timers

Monitor runs every five minutes. Prepare runs on the first calendar day at 10:02 UTC. Missed triggers do not catch up. If a build fails or a timer is missed, inspect journalctl --user -u quant@prepare.service before running prepare manually. The optional quant-tick-paper.timer is off by default. Enabling it authorizes recurring simulated orders weekdays 10:03–14:58 New York time every five minutes under the clock and risk gates. Logs are local only. Rotate runtime/events.log and monitor failed services externally.

## Recovery

Disable quant-tick-paper.timer and stop its service before intervention. PAPER_KILL_SWITCH=1 stops further sends on the next worker launch. Neither operation cancels outstanding broker orders. Inspect Alpaca order history by client ID, open orders, confirmed fills and local intents. Never delete or reset the ledger to retry. Unknown submissions, stale batches, unexpected positions, splits, terminal rejects or unfinished prior cycles require manual reconciliation. Back up SQLite before any repair. A pending fill can race a position snapshot. Repeat read-only monitoring after settlement. No automatic cancellation, corporate action adjustment or live execution.

## Lightsail bootstrap in Oregon

From a trusted checkout with recent boto3 and an authenticated AWS profile, run python deploy/lightsail.py for a read-only check. Run python deploy/lightsail.py --apply-account ACCOUNT_NUMBER only to create the billed quant-paper CloudFormation stack in us-west-2. The guard caps the base instance price at 24 USD/month, excluding taxes, excess data, API usage and backups. No snapshots, external logging or static IP are created. Never put credentials in user data.

Wait for stack creation and verify SSH is restricted to lightsail-connect. Use the Lightsail browser SSH console as ubuntu. Run cloud-init status --wait and check /var/lib/quant-base-ready. Clone the private repository into ~/quant-trading-agent using short-lived read-only GitHub authentication and run bash deploy/install.sh from the checkout. The installer does not install the trading timer. Configure the paper credentials and universe as above. Back up runtime off-host before enabling any worker. Delete the stack to end instance charges after preserving data. Stopping the instance does not remove it.

## Strategy isolation (supersedes the earlier allocation guidance)

After updating, run python operations.py prepare again before preview. The full plan remains a research artifact. Inspect runtime/routes.csv and monitor.json for actual eligibility. Momentum, factor and SPY each have an independent $20,000 ceiling before equity scaling. ML stays shadow-only and the ensemble stays quarantined even after IC improves. No automatic promotion. Known negative model IC alerts remain visible. Unknown alerts and account or integrity failures halt execution. A drawdown fifth percentile below −60% routes that strategy to cash. A new month's rebalance can therefore reduce existing positions. If no strategy qualifies the worker halts for review. Review any existing ledger before migrating. Do not change routing midcycle.

The first preparation each calendar month freezes the ML and ensemble cohorts in runtime/shadow. Subsequent preparations measure one full month from that month's adjusted closing prices to the next month's close, relative to SPY. See runtime/shadow_returns.csv. These are gross hypothetical returns without fees or fill modeling. Missing symbols are explicitly flagged. No prior returns are backfilled.

Run python screen.py separately to evaluate a third-party current S&P constituent snapshot from github.com/datasets/s-and-p-500-companies. Allow time and disk space for hundreds of SEC archives. Output is isolated under runtime/screens/TIMESTAMP. Review exclusions.csv and eligible.csv. Missing histories, missing or stale filings and duplicate issuers are excluded. A minimum of 250 eligible issuers is a screening guard only. Transport failures stop the run. The current constituent list and 120-month history requirement create selection bias. No automatic promotion to the pilot. The screen does not trade.

## Dynamic discovery (replaces the pilot in operations.py)

Run bash deploy/prepare.sh from the checkout. This installs the user service with a six-hour timeout, loads credentials via systemd and requests one preparation. It never enables a timer. Monitor via journalctl --user -u quant@prepare.service -n 15 --no-pager. After successful completion run .venv/bin/python audit_facts.py. Do not run competing preparation processes. The shared lock may delay monitoring during large downloads. Use only a dedicated account without open orders during migration.

Each run reads active Alpaca US equities, filters supported exchanges, tradability, fractional support and common-stock name patterns, and joins the SEC ticker/exchange file. The name rules are conservative heuristics. ADRs, funds, REITs, OTC and ambiguous records can be excluded. Review runtime/discovery/YYYY-MM/exclusions.csv and membership.csv. Current membership uses today's metadata. SIC divisions are broad proxies for sector limits. Only one share class per CIK is selected by dollar liquidity. SPY is a separate benchmark.

The final completed month is withheld from forecasts. At the preceding month-end require 20 matching SPY sessions, a $5 raw close, $5M mean daily VWAP times volume and $300M estimated capitalization from the latest eligible SEC common shares observation within 180 days. This approximation can be wrong around splits or multiple share classes. Missing cap data still excludes a stock from all strategies. Additional ratio failures appear in universe.csv under factor_status. Review scores.csv and monitor.json coverage before any order preview.

Momentum needs 14 closing prices for 12 returns plus the lag. Factor adds verified ratios. ML needs 88 continuous closes. Ensemble requires both. See the forward simulation policy below. Fewer than 250 covered issuers or insufficient strategy breadth blocks publication. Existing routing and account guards remain. Do not interpret model IC on today's survivors as a historical universe backtest.

Within a signal month the worker reuses compressed response pages and SEC documents on retries. Across months it refreshes adjusted history to capture revisions. Budget disk space for multiple archives. Monitor free space and preserve files needed for audits. Membership snapshots start at deployment. Historical memberships, corporate-action reconciliation and delisting returns are not supplied. The S&P screen remains a separate comparison. deploy/pilot.csv is a test fixture only.

## Forward simulation

After merging, run `bash deploy/prepare.sh` with execution disabled. Old v1 reports cannot authorize orders. Check monitor.json and routes.csv. Initially only SPY can qualify ($20,000 ceiling). Momentum and factor remain in cash until 60 consecutive marked months exist. ML and ensemble keep their research restrictions. Review positions before any rebalance since changed targets can cause paper sells.

Preserve runtime/forward. The first plan prepared by day 24 New York time is frozen for that month's closing entry. Late runs without a prior snapshot skip the month. Mark against the following month's adjusted close, including names that leave the screen. Missing or nonpositive prices interrupt the series pending resolution. Check forward_returns.csv for missing marks and gaps. Verify ticker changes and delistings manually. The series measures hypothetical monthly rebalances, independent of broker fills. Each dollar bought or sold costs an assumed 10 bps, including initial purchase. Turnover accounts for weight drift. Legacy shadow_returns.csv remains gross.

Resample the last 60 consecutive net returns in circular three-month blocks for 10,000 five-year paths. SPY uses the same window with one entry cost. The block length, costs and minimum history are assumptions. Percentiles describe scenarios conditional on a small sample. They cannot establish future loss odds.

For immediate research, run `.venv/bin/python walkforward.py`. Inspect runtime/momentum_proxy.csv. Each signal uses the same lagged momentum ranking and sector cap with a subsequent entry and exit. The panel uses current survivors and current sectors. It lacks historical membership, delisting proceeds and historical eligibility filters. Never use this proxy for routing. No historical factor or ensemble reconstruction uses today's filings.

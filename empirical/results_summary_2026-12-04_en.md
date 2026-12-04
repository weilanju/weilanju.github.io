# Unified Reporting Numbers (2026-12-04, final paper)

> Purpose: every outward-facing document (writing sample / SOP / CV / cold email) must use only the numbers in this file.
> Source of truth: the final paper `Information_Diffusion_Supply_Chain_Links_Lanju_Wei.pdf` (revised December 2026) and its reproduction in `outputs/repro_final_report.md` (129 of 129 rows reproduced).
> Superseded: `results_summary_2026-11-07_en.md`. The figures it carried for the BH q-value (p = 0.0107 → q = 0.027), the 500-draw network null (null mean +0.88%, permutation p = 0.004), the non-neighbour placebo (−0.080%, t = −1.28) and the upgrade/downgrade null means (+1.77% / +0.80%) are withdrawn.

## 0. Sample definition

- Entities: 53 AI-ecosystem companies (40 U.S.-traded operating firms and 13 unlisted or non-U.S. supply counterparties; 45 security tickers including 5 benchmarks).
- Relations: 76 raw inter-firm records (including 16 direct component supply and 4 foundry ties), de-duplicated to **19 verified point-in-time supply edges**, **12 of which link two U.S.-listed equities** — the event study can only use these 12.
- Analyst events (2023-01-03 to 2025-12-31, directional): **159 events**, **332 event–neighbour pairs** (217 upgrades / 115 downgrades).
- Abnormal return: stock return minus the same-day equal-weighted mean of the 40 AI stocks (not SPY).
- Stylized-fact panel: 40 U.S.-listed equities, **751 trading days**, 28,466 daily return observations.

## 1. Main effect

| Measure | Value | Test |
|---|---|---|
| Event-level signed AR, full sample | **+1.21%** | t = 2.54 unclustered / **2.54 date-clustered**, p = 0.0112 (136 date clusters) |
| Winsorized at ±1.5% (headline) | **+0.22%** | t = 2.71 unclustered / 2.73 date-clustered, p = 0.006 |
| Median / 10% trimmed mean | +0.260% / +0.323% | — |
| Dropping the 5 largest firm-days | +0.587% | t = 1.47 |
| Dropping the 10 largest firm-days | −0.051% | t = −0.17 |
| SPY market model (N = 87) | +0.317% | t = 1.27 |
| SOXX sector adjustment (N = 87) | +0.237% | t = 1.36 |
| Point-in-time-clean events only (N = 46) | +0.118% | t = 0.44 |
| Clustered by focal firm rather than by date | +1.210% | t = 1.22 (13 clusters) |

- BH-FDR across the five tested channels: **p = 0.0112 → q = 0.028**; winsorized **p = 0.006 → q = 0.016**.
- 5,000 degree-preserving rewirings: real **+1.56%** vs null mean **+0.86%** (95th percentile +1.43%, maximum +1.58%), **permutation p = 0.0014** (top 0.14% of the null).
- Directional asymmetry: permutation **p = 0.0006**.

## 2. By direction

| | Neighbour T+1 after upgrade | Neighbour T+1 after downgrade |
|---|---|---|
| Real supply edges | **+2.92%** (N = 217) | +1.00% (N = 115) |
| Degree-matched random networks | +1.73% | +0.77% |
| **Net increment of the edge** | **+1.19 pp** | **+0.24 pp (≈ 0)** |

## 3. Liquidity / size splits

| Split | Direction gap (upgrade − downgrade) | t (event-clustered) |
|---|---|---|
| Low liquidity (high Amihud) | **+4.54%** | 1.27 |
| Small cap | **+4.23%** | 1.54 |
| Directional gap controlling for Amihud illiquidity | +1.96% | 1.89 (13 clusters) |

Each cell holds only 4–6 firms: write "suggestive / consistent with", never "confirmed".

## 4. Falsification battery (Table 5)

| Check | Estimate | t |
|---|---|---|
| Non-neighbour placebo | −0.037% | −0.61 |
| Excluding neighbour earnings windows (±3 trading days) | +0.136% | 2.24 |
| Non-competitive, non-supply links | +0.019% | 0.48 |
| Controlling for the focal firm's own five-day pre-event return | +2.01 pp | 1.95 (marginal) |
| Winsorized pair-level baseline (332 pairs) | +0.137% | 2.32 / 2.09 |

Five checks pass cleanly; the sixth (own pre-event drift) is marginal.

## 5. Forecasting null (Table 2 Panel A)

| Model | MAPE | Hit rate |
|---|---|---|
| 7-day moving average | 4.160% | 49.27% |
| Lagged gradient-boosted trees | 2.318% | 49.00% |
| Four-agent composite | **2.323%** | 49.05% |
| Public-information-only | **2.316%** | 49.20% |
| Naive lagged close | **2.317%** | — (mean absolute daily return 2.31%) |

## 6. Lead-lag and earnings drift (Table 2 Panel B)

- Daily supply-chain lead-lag: b = −0.005, t = −0.18, IC = −0.011.
- Monthly: b = +0.105, **t = 1.623** (b_own t = 2.42).
- Quarterly earnings-surprise drift (1 / 5 / 10 days): hit 54.3 / 54.5 / 62.2%, IC +.035 / −.000 / −.042.
- Realized-volatility spillover: t_own = 12.87, t_neigh = −0.73.
- Directional lead-lag: in-sample t_sup→cust = +2.40; **Train b_sup = −0.053, Test b_sup = +0.258 (t = 3.56)**, ΔIC = −0.247 (fails out of sample).

## 7. Agent-based architectures (Table 3 Panel B, Table 4)

- Row 1 — deterministic mean-field HAM: **degenerate**. With all three noise sources removed the simulated return series is identically zero, so excess kurtosis and every autocorrelation are undefined; it trivially fails all three stylized facts (0 / 3).
- Row 2 — finite-agent binomial Lux-Marchesi (N = 500): **+31.40 / +0.1917 / +0.0255** (2 / 3, return-autocorrelation sign reversed).
- Supply-chain coupling ablation (a_net 0.00 / 0.30 / 0.45 / 0.60): |r| autocorr −0.001 / 0.037 / 0.139 / 0.316; return autocorr 0.086 / 0.179 / 0.517 / 0.845; excess kurtosis 2.35 / 2.25 / 2.18 / 2.08. Adding a price-level arbitrageur at a_net = 0.45 lowers return autocorrelation to 0.496.

## 8. Variational-inequality diagnostics (Table 7)

- 11-node largest connected component; F(x) = (I + βL)x − b with L = I − W for row-stochastic W.
- λ_max(L) = 2.0 (bipartite hub geometry); the synchronous best-response error eigenvalue is **−β/(1+β) < 0** for every β > 0, so the iterate flips sign at every step.
- Euclidean strong monotonicity holds only for **β < 1/0.1424 ≈ 7.02**.
- Asynchrony (β = 1, updates per round): synchronous 11 (ratio 1.00); round-robin 9.28 / 9.38 / 9.75; mini-batch 3.77; dispersion 4.9%.

## 9. Known limitations

1. Statistical power: 12 U.S.-tradable edges around two hubs, 159 events.
2. Along-edge transmission versus sector timing and price pressure cannot yet be separated.
3. Benchmark dependence: the equal-weight peer basket, the market model and the sector adjustment give a spectrum from significant to insignificant.
4. Disclosure timing versus event-study design: enforcing the point-in-time rule leaves 46 events and the effect disappears.
5. Tail dependence and fragile inference: the raw mean rests on a few extreme firm-days, and the clustering dimension (date versus focal firm) changes the conclusion.
6. Finite-agent ABMs still lack an estimable stochastic likelihood.

# Empirical Track — Supply-Chain Information Diffusion

Event-study and lead-lag evidence on the same 40-firm AI-infrastructure panel behind
[`market-sim/`](../market-sim/). Where the simulation asks *what extra information can add*,
this track asks *what the realized data actually show*: whether economically linked firms react
to each other's disclosures, in what order, and whether that reaction survives market and
industry controls and network nulls.

## What's here

| File | What it is |
|---|---|
| `supply_chain_diffusion_all.py` | The 14 modules merged into one readable file: event-signal mapping, stylized facts, lead-lag panel, earnings event study, three diffusion sub-questions, supplier→customer robustness, out-of-sample test, minimal ABM, an exact Lux-Marchesi (2000) replication, and the supply-chain ABM with ablation. Each module prints its own results and can be read independently. |
| `reproduce_paper_final.py` | Reproduction driver for the final paper (revised December 2026): Table 1, Table 2 Panel A/B, Table 3 Panel A/B, Table 4, Table 5, Table 6 Panel A/B, Table 7 and Appendix A. Writes `outputs/repro_final_report.md` and `outputs/repro_final_results.json`. |
| `reproduce_paper_extra.py` | Implementations reused by the driver: Table 2 Panel B (daily/monthly lead-lag, volatility spillover, IS/OOS split), Table 3 Panel B (deterministic mean-field HAM; the stochastic specification is retained only for audit) and Table 6 Panel A channel 2. |
| `det_meanfield_ham.py` | The deterministic mean-field HAM of Table 3 Panel B row 1: all three noise sources of `minimal_abm.run_ham` removed. Its simulated return series is identically zero, so excess kurtosis and every autocorrelation are undefined. |
| `results_summary_2026-12-04_en.md` | The unified result table for the final paper: every reported number on one page, each traceable to a paper table. |
| `outputs/repro_final_report.md` | Paper-versus-reproduced comparison for the final paper (129 rows, all matching). |
| `outputs/repro_final_results.json` | Every reproduced value at full precision. |
| `full_reasoning_notes_v2_en.pdf` | Working notes (English, v2, dated 2026-11-17). Written before the December 2026 revisions: the figures it quotes for the placebo, the network-null means and the BH q-values were superseded. Use `results_summary_2026-12-04_en.md` for every outward-facing number. |

## Results in one line

Disclosure-linked reactions exist and cluster along disclosed relations; the effects are small,
survive the strictest controls only partially, and are reported as measured — including the nulls
(position × speed; several robustness checks).

## Data note

The panel is derived from licensed market data and is **not redistributed** here. The scripts read
`ai_infra_2022_2026_v3_data.db`, so the event study is auditable rather than fully reproducible
from this repository alone. The code documents the full method; the reasoning notes record every
design decision, so the analysis can be followed and re-built from public sources. If you want the
extracted panel or the per-module scripts, email me.

Working notes and the result table are in English. Every module header and variable in the code
is in English.

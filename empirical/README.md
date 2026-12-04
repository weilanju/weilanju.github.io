# Empirical Track — Supply-Chain Information Diffusion

Event-study and lead-lag evidence on the same 40-firm AI-infrastructure panel behind
[`market-sim/`](../market-sim/). Where the simulation asks *what extra information can add*,
this track asks *what the realized data actually show*: whether economically linked firms react
to each other's disclosures, in what order, and whether that reaction survives market and
industry controls and network nulls.

Official figures for outward-facing material are those in the writing sample,
[Information Diffusion along Supply-Chain Links](../Information_Diffusion_Supply_Chain_Links_Lanju_Wei.pdf)
(working paper, December 2026), and in [`outputs/repro_final_report.md`](outputs/repro_final_report.md).

## What's here

| File | What it is |
|---|---|
| `supply_chain_diffusion_all.py` | The 14 modules merged into one readable file: event-signal mapping, stylized facts, lead-lag panel, earnings event study, three diffusion sub-questions, supplier→customer robustness, out-of-sample test, minimal ABM, an exact Lux-Marchesi (2000) replication, and the supply-chain ABM with ablation. Each module prints its own results and can be read independently. |
| `reproduce_paper_final.py` | Reproduction script for the finalized paper (December 2026 version), covering the main published tables. |
| `reproduce_paper_extra.py` | Additional reproduction checks issued with the finalized paper (stylized facts, forecast baselines, earnings-drift battery, ABM ablation, and related channels). |
| `det_meanfield_ham.py` | Deterministic mean-field heterogeneous-agent model (no noise), used alongside the reproduction scripts. |
| `outputs/repro_final_report.md` | Unified reproduction report for the finalized paper. |
| `outputs/repro_final_results.json` | Machine-readable reproduction results accompanying the report. |

## Results in one line

Disclosure-linked reactions exist and cluster along disclosed relations; the effects are small,
survive the strictest controls only partially, and are reported as measured — including the nulls
(position × speed; several robustness checks).

## Data note

The panel is derived from licensed market data and is **not redistributed** here. The code
documents the full method, so the analysis can be followed and re-built from public sources.
If you want the extracted panel or the per-module scripts, email me.

Every module header and variable in the code is in English.

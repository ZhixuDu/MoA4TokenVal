# Reproducing the paper's figures and tables

These steps use only the data included in this repository: no GPU, model weights or large intermediates (a few minutes on a CPU). Run them from the repository root after installing `requirements.txt`.

These steps need no GPU, model weights or large intermediates (a few minutes on a CPU).

```sh
python paper/figure_source/export_plot_data.py         # agreement.csv, handovers.csv, figure_metadata.json
python paper/figure_source/make_tables.py              # Table 1 and Tables A1, A3-A9
python scripts/project_published_latency.py            # paper/latency/*: projected latency per policy
python paper/figure_source/make_allocation_tables.py   # Tables A10, A11 (prints the 32.6% draft-token reduction)
python paper/figure_source/make_figures.py             # Figures 1, 2, 6
python paper/figure_source/render_figure3.py           # Figure 3
python paper/figure_source/render_handovers.py         # Figure 4
python paper/figure_source/render_published_latency.py # Figure 5
```

Tables are written to `paper/generated/` and figures to `paper/figures/`. On the included data these steps regenerate Figures 1–6 with the same text and page geometry as the paper, and the rows of Table 1 and Tables A1 and A3–A11 exactly. Table A2 (model roles) is the model panel in [PIPELINE.md](PIPELINE.md#model-panel).

## Figure and table map

| Paper item | Script | Input |
|---|---|---|
| Fig. 1 (measurement grid, token distribution) | `paper/figure_source/make_figures.py` | `paper/generated/measurement_example.json`, `concentration.csv` (from `export_revision_data.py`) |
| Fig. 2 (token-level MoA selector) | `paper/figure_source/make_figures.py` | `paper/generated/measurement_example.json` |
| Fig. 3 (distribution and FLOP concentration, three panels) | `paper/figure_source/render_figure3.py` | `paper/figure3/*` (from `prepare_figure3_data.py`) |
| Table 1 (family agreement) | `make_tables.py` → `family_table.tex` | `analysis/r5c_results.json`, `paper/generated/bootstrap_sd.json` |
| Fig. 4 (handovers) | `paper/figure_source/render_handovers.py` | `paper/generated/handovers.csv`, `bootstrap_sd.json` |
| Fig. 5 (MATH-500 accuracy vs. projected latency) | `paper/figure_source/render_published_latency.py` | `paper/latency/summary.csv` |
| Fig. 6 (agreement per benchmark) | `paper/figure_source/make_figures.py` | `paper/generated/agreement.csv`, `figure_metadata.json`, `bootstrap_sd.json` |
| Table A1 (coverage) | `make_tables.py` → `coverage_table.tex` | `analysis/numerical_audit.json` (from `scripts/coverage_audit.py`) |
| Table A3 (per-dataset correlations) | `make_tables.py` → `dataset_correlations.tex` | `analysis/expanded_h2.json` |
| Table A4 (robustness) | `make_tables.py` → `robustness_table.tex` | `analysis/{results,sensitivity}_*.json`, `r1_battery`, `r4_baselines`, `criterion_battery`, `r2_results` |
| Table A5 (Gini) | `make_tables.py` → `gini_table.tex` | `paper/generated/architecture_flops_summary.json` (from `compute_resolved_concentration.py`) |
| Table A6 (concentration conventions) | `make_tables.py` → `appendix_concentration_table.tex` | `paper/figure3/validation-data.json`, `resolved_baseline.json` |
| Table A7 (FlexiDepth) | `make_tables.py` → `flexi_table.tex` | `analysis/flexi_correlation.json` |
| Table A8 (handover length) | `make_tables.py` → `length_table.tex` | `analysis/r5_results.json` |
| Table A9 (full-suffix handovers) | `make_tables.py` → `suffix_table.tex` | `analysis/sustained_results.json` |
| Table A10 (all allocation policies) | `make_allocation_tables.py` | `paper/latency/summary.csv`, `experiments/live-allocation/summary.csv` |
| Table A11 (paired allocation differences) | `make_allocation_tables.py` | `paper/latency/per_item_projection.csv`, `experiments/live-allocation/paired-differences.csv` |
| Appendix E.2 sensitivity ranges (8.3–24.7%, 7.3–18.4%) | `scripts/project_published_latency.py` | `paper/latency/sensitivity.csv` |

Text-only numbers and their sources: acceptance proxies (0.150/0.199, 0.179/0.384) are in `analysis/r6_results.json`; R1-Distill-Qwen and Qwen3-30B-A3B agreement (0.255/0.379, 0.267/0.369, 0.520) in `moe_ladderD.json`; MATH-500 difficulty strata (0.315/0.460, 0.337/0.464) in `r9_results.json`; surface-feature R² (0.025/0.032) in `r4_baselines.json`; second-target and memorization results (0.328/0.409, 0.574/0.653, 33 flagged items) in `r2_results.json`; the two-generator intersection check (0.319/0.415) in `numerical_audit.json`; the FlexiDepth verified-addition subset (0.273) in `flexi_verified_subset.json`; the reference-cost / continuation-loss correlation (0.195) in `sustained_results.json`.

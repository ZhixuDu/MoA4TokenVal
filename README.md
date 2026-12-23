# What Does a Token Cost? A Mixture-of-Agents Measurement of Sufficient Per-Token Compute

Code and result summaries for the ICLR 2027 paper
([arXiv:2610.02491](https://arxiv.org/abs/2610.02491), [project page](https://zhixudu.github.io/projects/token-cost/)).

Zhixu Du, Weijia Han, Hai (Helen) Li, Yiran Chen

## What the paper measures

The paper measures how much computation each generated token needs. A panel of fifteen language models from three families (Qwen2.5, OLMo-2 and DeepSeek-R1-Distill-Qwen) tries to reproduce a checker-verified reference response token by token. Each model is conditioned on the correct preceding reference tokens (teacher forcing). A token's *sufficient compute* is the architecture-derived prediction FLOPs of the cheapest panel model whose greedy prediction equals the reference token. This is an observed upper bound on what the token requires. The paper then asks three questions. Where is this compute concentrated? Do model families agree on which tokens are expensive? Can routing and speculative decoding use the resulting per-token map?

## Key results

| Result | Value | Where |
|---|---|---|
| Share of reference tokens reproduced by Qwen2.5-0.5B (GSM8K, MATH-500, HumanEval) | 91.86–95.24% | Fig. 1, Fig. 3 |
| FLOP share of the most expensive 10% of tokens: Qwen / OLMo / R1-Distill-Qwen | 63.66–79.54% / 63.75–69.37% / 67.19–74.76% | Fig. 3, Table A6 |
| FLOP share of the most expensive 1% | 52.94–60.14% / 16.25–19.87% / 11.47–15.02% | Fig. 3, Table A6 |
| Cross-family partial Spearman (Qwen refs / Llama refs): Qwen–OLMo, Qwen–Falcon, OLMo–Falcon | 0.322 / 0.417, 0.380 / 0.475, 0.398 / 0.447 (each ± 0.003) | Table 1 |
| 0.5B handover from the reference midpoint, accuracy difference vs. 72B at L = 1 and L = 64 tokens | −0.09 ± 0.19 and −9.44 ± 0.50 pp | Fig. 4a, Table A8 |
| MATH-500 routing: MoA-map routing vs. best confidence cascade (θ = 0.99) | 69.6% at 5.12 s vs. 68.4% at 7.59 s projected latency | Fig. 5a, Table A10 |
| MATH-500 drafting: MoA-map vs. fixed 16-token window | 301,691 vs. 447,731 draft tokens (32.6% fewer); 3.99 vs. 4.98 s | Fig. 5b, Tables A10–A11 |

Fig. 3 assigns each unresolved token (no panel model matches) twice the prediction FLOPs of the panel's largest model. Table A6 also gives resolved-only shares. The latency coordinates are projections anchored to published Qwen2.5 vLLM/A100 benchmarks (Appendix E.2), not measured deployment latency. In the allocation study the MoA map is supplied as an oracle.

## Repository layout

```
src/                     measurement pipeline and analyses (run as python -m src.<module>)
scripts/                 latency projection, coverage audit, criterion battery, bootstrap-SD helpers (scripts/sd/)
configs/                 pinned model configurations used for FLOP counting
analysis/                result summaries (JSON) produced by the src/run_* analyses
experiments/live-allocation/  MATH-500 allocation run: manifest, runtime settings, per-policy summary, paired differences
paper/figure_source/     figure and table generators
paper/generated/         figure inputs and generated LaTeX tables
paper/figure3/           Figure 3 / Table A6 plot data
paper/latency/           latency projection: per-response ledgers, coefficients, summaries, sensitivity grid
tests/                   unit tests
```

## Installation

Two environments were used.

```sh
# CPU environment: analyses, tables, figures, tests
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# GPU environment: vLLM generation/scoring and the live allocation runs (Python 3.11)
pip install -r requirements-gpu.txt
```

Figure rendering uses the [Tectonic](https://tectonic-typesetting.github.io) TeX engine to typeset text in the paper's Times font. Set `TECTONIC` if it is not on `PATH`. All commands below run from the repository root.

## Reproduce the figures and tables from the included data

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

Tables are written to `paper/generated/` and figures to `paper/figures/`. On the included data these steps regenerate Figures 1–6 with the same text and page geometry as the paper, and the rows of Table 1 and Tables A1 and A3–A11 exactly. Table A2 (model roles) is the model panel listed below.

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

## Full pipeline

The full measurement regenerates the large intermediates that this repository does not ship (about 70 GB in total):

| Directory | Contents | Produced by |
|---|---|---|
| `data/` | benchmark items (`items.jsonl` is 7.4 GB, mostly LiveCodeBench test cases), GSM-Symbolic and FlexiPatterns items | `datasets_prep`, `symbolic_prep`, `flexi_prep` |
| `refs/` | four sampled responses per prompt from each generator | `gen_references` |
| `pools/`, `pools-t2/`, `pools-flexi/` | first (and second) checker-passing reference per item | `build_pools`, `pools_t2`, `flexi_prep` |
| `tf/`, `tf-t2/`, `tf-flexi/` | teacher-forced scores: per position, target rank and log-probability, argmax, character offsets, top-20 distribution | `tf_score` |
| `cache/`, `cache-t2/` | per-family position tables with match indicators for every panel model | `build_cache` |
| `analysis/word_table*/` | word-aligned reproduction indices and controls for cross-family comparisons | `build_word_table` |
| `audit/`, `sustained/`, `lengthsweep/` | memorization probes and handover rollouts | `memorization_audit`, `sustained_*`, `length_*` |
| `experiments/live-allocation/full/` | per-batch outputs of the MATH-500 allocation run | `live_allocation` |

GPU steps choose devices from `CUDA_VISIBLE_DEVICES` (the first n listed devices; 0..n-1 if unset), and `GPU_MEMORY_UTILIZATION` (default 0.90) sets the vLLM memory fraction. 70B-class models use tensor parallelism over four GPUs. The steps below give one representative command per stage; loop over the listed model keys, generators and datasets.

**1. Benchmarks** (CPU; downloads from the Hugging Face Hub)

```sh
python -m src.datasets_prep --out data/items.jsonl   # 12 benchmarks, 50,019 prompts
python -m src.symbolic_prep                         # data/items_symbolic.jsonl (GSM-Symbolic)
python -m src.flexi_prep --src <FlexiPatterns parquet dir>   # data/items_flexi.jsonl, pools-flexi/
```

**2. Reference generation** (GPU; K = 4 samples, temperature 0.7, top-p 0.95)

```sh
python -m src.gen_references --model-key qwen72b          # also: llama70b
python -m src.gen_references --model-key qwen3moe --datasets gsm8k math500 humaneval
python -m src.gen_references --model-key qwen72b --items data/items_symbolic.jsonl   # also llama70b
```

**3. Verification and pools** (CPU)

```sh
python -m src.build_pools
python -m src.build_pools --items data/items_symbolic.jsonl --datasets gsm_symbolic
python -m src.pools_t2                                   # second verified response per item
```

**4. Teacher-forced scoring** (GPU). Ladder keys: `qwen0.5b qwen1.5b qwen3b qwen7b qwen14b qwen32b qwen72b`, `olmo1b olmo7b olmo13b olmo32b`, `r1qwen1.5b r1qwen7b r1qwen14b r1qwen32b`, `falcon1b falcon3b falcon7b falcon10b`, and the surprisal probe `llama8b-probe`.

```sh
python -m src.tf_score --ladder-key qwen0.5b --generator-key qwen72b      # every ladder key x {qwen72b, llama70b}
python -m src.tf_score --ladder-key qwen0.5b --generator-key qwen3moe --datasets gsm8k math500 humaneval
python -m src.tf_score --ladder-key qwen0.5b --generator-key qwen72b --datasets gsm_symbolic --items data/items_symbolic.jsonl
python -m src.tf_score --ladder-key qwen0.5b --generator-key qwen72b --pools pools-t2 --outdir tf-t2
python -m src.tf_score --ladder-key qwen0.5b --generator-key flexi --pools pools-flexi --items data/items_flexi.jsonl --outdir tf-flexi
```

**5. Caches and word tables** (CPU)

```sh
python -m src.build_cache --ladder qwen --generator qwen72b --dataset gsm8k   # ladders: qwen olmo falcon r1qwen probe
python -m src.build_word_table --generator-key qwen72b                        # also llama70b
python -m src.build_word_table --generator-key qwen3moe --datasets gsm8k math500 humaneval
```

**6. Reproduction analyses** (CPU; write `analysis/*.json`)

```sh
python -m src.run_analysis --generator-key qwen72b        # also llama70b; primary agreement statistic
python -m src.run_sensitivity --generator-key qwen72b     # also llama70b
python -m src.run_expanded_h2                             # per-benchmark agreement (Fig. 6, Table A3)
python -m src.run_r1_battery                              # frequency/entropy and loss-gap controls
python -m src.run_r4_baselines                            # smallest-model surprisals, high-confidence subset, surface features
python -m src.run_r5c_analysis                            # Falcon3 panel (Table 1)
python -m src.run_r6_acceptance                           # speculative-acceptance proxies
python -m src.run_r9_difficulty                           # MATH-500 difficulty strata
python -m src.run_moe_ladderD                             # Qwen3-30B-A3B text, R1-Distill-Qwen panel
python -m src.run_flexi_analysis                          # FlexiDepth comparison (Table A7)
PYTHON=python bash scripts/run_criterion_battery.sh       # top-five and p >= 0.5 criteria
python -m src.memorization_audit --model-key qwen0.5b     # GPU; also qwen1.5b qwen7b qwen72b olmo1b olmo7b olmo32b
python -m src.run_r2_analysis                             # needs step 7; memorization screen, GSM-Symbolic, second target
python scripts/coverage_audit.py                          # Table A1 counts, intersection check
python paper/figure_source/export_revision_data.py        # Fig. 1 data
python paper/figure_source/prepare_figure3_data.py        # Fig. 3 / Table A6 data
python paper/figure_source/compute_resolved_concentration.py   # Table A5 data
```

**7. Handover experiments** (GPU rollouts, CPU verification; 1,758 core items with references from both generators)

```sh
python -m src.sustained_plan --n-per-ds 100000           # all intersection items x 5 start fractions
python -m src.sustained_switch --model-key qwen0.5b      # also qwen1.5b qwen7b qwen32b qwen72b
python -m src.sustained_verify --model-key qwen0.5b      # same model keys
python -m src.run_sustained_analysis                     # Table A9, Fig. 4b
python -m src.length_sweep --model-key qwen0.5b          # also qwen1.5b qwen7b: small-model inserts
python -m src.length_resume                              # 72B continuation and paired control
python -m src.run_r5_analysis                            # Table A8, Fig. 4a
```

**8. MATH-500 allocation** (GPU: target on four A100 80GB, draft sharing one of them; Transformers backend, BF16 weights, FP32 vocabulary projection)

```sh
ALLOC_TARGET_GPUS=0,1,2,3 python -m src.live_allocation --datasets math500 --batch-size 32
python -m src.analyze_live_allocation --run experiments/live-allocation/full --out experiments/live-allocation --datasets math500
python scripts/project_published_latency.py --data experiments/live-allocation/scored-items.jsonl
```

`live_allocation` loads `Qwen/Qwen2.5-72B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` at the pinned revisions in `experiments/live-allocation/manifest.json` from the local Hugging Face cache.

**9. Bootstrap standard deviations** (CPU; 2,000 item-cluster resamples, seed 20260729)

```sh
python scripts/sd/prepare_sd_inputs.py
python scripts/sd/prepare_sd_extended.py
python paper/figure_source/bootstrap_sd.py work/bootstrap_sd/jobs-basic.json
python paper/figure_source/bootstrap_sd.py work/bootstrap_sd/jobs-extended.json
python scripts/sd/compute_sd_interventions.py
python scripts/sd/collect_bootstrap_sd.py                # paper/generated/bootstrap_sd.json
```

Then run the figure and table steps above. Some docstrings refer to "DEVIATIONS" or to hypothesis labels (H1, H2, ...). These name entries in the authors' internal pre-registration log, which is not part of this release. H2 is the cross-family agreement statistic reported in Table 1.

## Model panel

| Role | Hugging Face model IDs |
|---|---|
| Qwen2.5 panel | `Qwen/Qwen2.5-{0.5B,1.5B,3B,7B,14B,32B,72B}-Instruct` |
| OLMo-2 panel | `allenai/OLMo-2-0425-1B-Instruct`, `allenai/OLMo-2-1124-7B-Instruct`, `allenai/OLMo-2-1124-13B-Instruct`, `allenai/OLMo-2-0325-32B-Instruct` |
| R1-Distill-Qwen panel | `deepseek-ai/DeepSeek-R1-Distill-Qwen-{1.5B,7B,14B,32B}` |
| Falcon3 panel (cross-family replication) | `tiiuae/Falcon3-{1B,3B,7B,10B}-Instruct` |
| Reference generators | `Qwen/Qwen2.5-72B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct`, `Qwen/Qwen3-30B-A3B` (thinking disabled; sensitivity check) |
| Surprisal probe | `meta-llama/Llama-3.1-8B-Instruct` |

The 15-model measurement panel is Qwen2.5 (7), OLMo-2 (4) and R1-Distill-Qwen (4). `configs/model_architectures.json` and `configs/model_architectures_r1.json` hold the model configurations used for FLOP counting, with pinned revisions and file hashes.

## Datasets

GSM8K (`openai/gsm8k`, main, test), MATH-500 (`HuggingFaceH4/MATH-500`), HumanEval (`openai_humaneval`) form the core. Extensions: LiveCodeBench (`livecodebench/code_generation`, stdin/stdout subset), NQ-Open (`google-research-datasets/nq_open`, validation), MBPP+ (`evalplus/mbppplus`), AIME 2024 (`HuggingFaceH4/aime_2024`), ARC-Challenge (`allenai/ai2_arc`), BBH (`lukaemon/bbh`), MMLU (`cais/mmlu`), MMLU-Pro (`TIGER-Lab/MMLU-Pro`), HellaSwag (`Rowan/hellaswag`). Robustness: GSM-Symbolic (`apple/GSM-Symbolic`, main) and the FlexiPatterns-Llama-3-8B-Instruct generations released with FlexiDepth (arXiv:2503.23798).

This repository contains no model-generated reference texts. If you generate references with `meta-llama/Llama-3.3-70B-Instruct`, those outputs are subject to the Llama 3.3 Community License.

## Hardware

Generation and teacher-forced scoring ran on one server with eight NVIDIA A100-SXM4 80 GB GPUs, using vLLM 0.14.1 in BF16. The allocation runs used PyTorch 2.9.1 with the 72B target sharded over four A100 80 GB GPUs and the 0.5B draft on one of them. Everything in "Reproduce the figures and tables from the included data" runs on a CPU.

## Tests

```sh
python -m pytest tests
```

`tests/test_live_allocation.py` needs PyTorch and Transformers (GPU environment; it runs on CPU). `tests/test_datasets_prep.py` reads benchmark data from the Hugging Face Hub or the local datasets cache.

## Citation

```bibtex
@inproceedings{du2027tokencost,
  title     = {What Does a Token Cost? A Mixture-of-Agents Measurement of Sufficient Per-Token Compute},
  author    = {Du, Zhixu and Han, Weijia and Li, Hai (Helen) and Chen, Yiran},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2610.02491},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url       = {https://arxiv.org/abs/2610.02491}
}
```

## License

MIT (see `LICENSE`). Models and datasets keep their own licenses.

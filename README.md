<div align="center">

# What Does a Token Cost?

### A Mixture-of-Agents Measurement of Sufficient Per-Token Compute

[Zhixu Du](https://zhixudu.github.io), Weijia Han, Hai (Helen) Li, Yiran Chen

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2610.02491-b31b1b?style=flat-square)](https://arxiv.org/abs/2610.02491)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb?style=flat-square)](https://zhixudu.github.io/projects/token-cost/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

**For every token of a verified answer, we find the smallest language model that would have produced it.** Most tokens need only a 0.5B model; a few percent of tokens carry most of the compute.

<p align="center">
  <img src="assets/overview.png" width="900" alt="Left: a grid of model sizes (0.5B to 72B) by reference tokens, marking which models reproduce each token and the smallest one that does. Right: the 0.5B model reproduces 91.9% of GSM8K, 94.2% of MATH-500 and 95.2% of HumanEval tokens.">
</p>

## News

- **[2026/12]** Code and result data released.
- **[2026/12]** Accepted to **ICLR 2027**.
- **[2026/10]** Paper on [arXiv](https://arxiv.org/abs/2610.02491).

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Installation](#installation)
- [Quick start: reproduce the figures and tables](#quick-start-reproduce-the-figures-and-tables)
- [Full pipeline](#full-pipeline)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## How it works

A panel of 15 open models from three families (Qwen2.5 0.5B–72B, OLMo-2 1B–32B, DeepSeek-R1-Distill-Qwen 1.5B–32B) reads a checker-verified reference answer under teacher forcing. At each position, the token's **sufficient compute** is the prediction FLOPs of the cheapest model whose greedy prediction equals the reference token. This is an observed upper bound on what the token needs. The same minimum is what an oracle token-level mixture-of-agents controller pays, so the per-token map also measures the headroom for routing and speculative decoding.

<p align="center">
  <img src="assets/moa_selector.png" width="820" alt="At each reference state, every panel model predicts the next token; the oracle controller selects the smallest matching model, giving one selected model per token.">
</p>

## Results

**Compute is concentrated in a few tokens.** On GSM8K, MATH-500 and HumanEval, the most expensive 10% of tokens account for most of the estimated FLOPs.

| Panel | Top 1% of tokens | Top 10% of tokens |
|---|---:|---:|
| Qwen2.5 | 52.94–60.14% | **63.66–79.54%** |
| OLMo-2 | 16.25–19.87% | 63.75–69.37% |
| R1-Distill-Qwen | 11.47–15.02% | 67.19–74.76% |

<p align="center">
  <img src="assets/flop_concentration.png" width="900" alt="Token reproduction shares and cumulative FLOPs versus the most expensive tokens for Qwen2.5, OLMo-2 and R1-Distill-Qwen on GSM8K, MATH-500 and HumanEval.">
</p>

**Model families agree on which tokens are expensive.** Partial Spearman correlation of word-level reproduction indices between families, pooled over GSM8K, MATH-500 and HumanEval and controlling for generator surprisal, probe surprisal and position (references written by Qwen2.5-72B / Llama-3.3-70B):

| Qwen–OLMo | Qwen–Falcon3 | OLMo–Falcon3 |
|---:|---:|---:|
| 0.322 / 0.417 | 0.380 / 0.475 | 0.398 / 0.447 |

**The per-token map is useful for allocation.** On MATH-500 with a Qwen2.5-72B target and a 0.5B draft model (projected latency on A100):

| Use | Baseline | With the MoA map |
|---|---|---|
| Model routing | best confidence cascade: 68.4% at 7.59 s | **69.6% at 5.12 s** |
| Speculative drafting | fixed 16-token window: 447,731 draft tokens, 4.98 s | **301,691 draft tokens (−32.6%), 3.99 s** |

<p align="center">
  <img src="assets/allocation.png" width="820" alt="Accuracy versus projected generation latency on MATH-500 for model routing and speculative decoding policies.">
</p>

The map is supplied as an oracle in these experiments. Latencies are projections anchored to published Qwen2.5 vLLM/A100 benchmarks (paper Appendix E.2), not measured deployment latency.

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/ZhixuDu/MoA4TokenVal.git
   cd MoA4TokenVal
   ```

2. Install the analysis environment (CPU is enough for everything in the quick start).

   ```bash
   conda create -n tokencost python=3.11 -y
   conda activate tokencost
   pip install -r requirements.txt
   ```

3. *(Optional, for the full pipeline)* install the GPU environment: vLLM 0.14.1, PyTorch 2.9.1, Transformers 4.57.6.

   ```bash
   pip install -r requirements-gpu.txt
   ```

Figure rendering uses the [Tectonic](https://tectonic-typesetting.github.io) TeX engine for the paper's Times font. Set `TECTONIC` if it is not on your `PATH`.

## Quick start: reproduce the figures and tables

The repository ships the result summaries behind every figure and table, so the paper's figures and tables can be rebuilt on a CPU in a few minutes:

```bash
python paper/figure_source/export_plot_data.py          # plot data
python paper/figure_source/make_tables.py               # Table 1, Tables A1, A3–A9
python scripts/project_published_latency.py             # latency projection
python paper/figure_source/make_allocation_tables.py    # Tables A10, A11 (prints the 32.6% reduction)
python paper/figure_source/make_figures.py              # Figures 1, 2, 6
python paper/figure_source/render_figure3.py            # Figure 3
python paper/figure_source/render_handovers.py          # Figure 4
python paper/figure_source/render_published_latency.py  # Figure 5
```

Tables go to `paper/generated/` and figures to `paper/figures/`. They match the paper exactly. [docs/REPRODUCE.md](docs/REPRODUCE.md) maps every figure, table and in-text number to its script and input file.

## Full pipeline

The full measurement (reference generation, verification, teacher-forced scoring of all panel models, caches, analyses, handover rollouts and the MATH-500 allocation run) regenerates about 70 GB of intermediates that are not shipped here. It ran on eight A100 80 GB GPUs. Step-by-step commands, the model panel with exact Hugging Face IDs, and the datasets are in [docs/PIPELINE.md](docs/PIPELINE.md).

| Stage | Entry point | Hardware |
|---|---|---|
| 1. Benchmarks | `python -m src.datasets_prep` | CPU |
| 2. Reference answers | `python -m src.gen_references` | GPU |
| 3. Verification | `python -m src.build_pools` | CPU |
| 4. Teacher-forced scoring | `python -m src.tf_score` | GPU |
| 5. Per-token cost tables | `python -m src.build_cache`, `src.build_word_table` | CPU |
| 6. Analyses | `python -m src.run_analysis` and `src.run_*` | CPU |
| 7. Handover experiments | `python -m src.sustained_*`, `src.length_*` | GPU |
| 8. Allocation (routing, drafting) | `python -m src.live_allocation` | 4× A100 |

## Repository layout

```
src/                  measurement pipeline and analyses (python -m src.<module>)
scripts/              latency projection, coverage audit, bootstrap helpers
configs/              pinned model configurations for FLOP counting
analysis/             result summaries (JSON) behind the paper's numbers
experiments/          MATH-500 allocation run: manifest, settings, summaries
paper/                figure and table generators and their input data
docs/                 REPRODUCE.md (figure/table map), PIPELINE.md (full pipeline)
tests/                unit tests (python -m pytest tests)
```

## Citation

If you find this work useful, please cite:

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

Code is released under the [MIT License](LICENSE). Models and datasets keep their own licenses. This repository contains no model-generated reference texts; references you generate with Llama-3.3-70B are subject to the Llama 3.3 Community License.

## Acknowledgements

The measurement panel uses open models from [Qwen](https://huggingface.co/Qwen), [AllenAI OLMo](https://huggingface.co/allenai), [DeepSeek](https://huggingface.co/deepseek-ai) and [TII Falcon](https://huggingface.co/tiiuae). Generation and scoring use [vLLM](https://github.com/vllm-project/vllm).

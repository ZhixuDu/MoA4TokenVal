# Full measurement pipeline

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

Then run the figure and table steps in [REPRODUCE.md](REPRODUCE.md). Some docstrings refer to "DEVIATIONS" or to hypothesis labels (H1, H2, ...). These name entries in the authors' internal pre-registration log, which is not part of this release. H2 is the cross-family agreement statistic reported in Table 1.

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

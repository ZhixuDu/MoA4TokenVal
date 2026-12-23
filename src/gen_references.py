"""Reference generation (spec §1): K samples per item from a generator model.

Runs in the GPU environment (requirements-gpu.txt). Reads data/items.jsonl, writes
refs/<model_key>/<dataset>.jsonl (+ manifest.json). Idempotent per dataset:
a dataset file with all item_ids present is skipped on rerun.

Per-token chosen logprobs are stored — they are S_gen for diagonal cells.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import wait_for_gpus, mem_util_fraction  # noqa: E402

MODELS = {
    # key: (hf_id, tensor_parallel, need_mb_per_gpu)
    "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", 4, 49000),
    "llama70b": ("meta-llama/Llama-3.3-70B-Instruct", 4, 49000),
    "qwen3moe": ("Qwen/Qwen3-30B-A3B", 2, 42000),
    "smoke": ("Qwen/Qwen2.5-1.5B-Instruct", 1, 9000),
}

MAX_TOKENS = {"gsm8k": 512, "gsm_symbolic": 512, "math500": 1024, "humaneval": 512,
              "livecodebench": 1024, "mbppplus": 512, "nq_open": 64,
              "aime": 2048, "arc_challenge": 512, "bbh": 768,
              "mmlu": 512, "mmlu_pro": 768, "hellaswag": 384}

SEED = 20260729
K = 4


def load_items(path, datasets=None, limit=None):
    by_ds = {}
    with open(path) as f:
        for line in f:
            it = json.loads(line)
            if datasets and it["dataset"] not in datasets:
                continue
            by_ds.setdefault(it["dataset"], []).append(it)
    if limit:
        by_ds = {d: v[:limit] for d, v in by_ds.items()}
    return by_ds


def already_done(out_path, item_ids):
    if not out_path.exists():
        return False
    seen = set()
    with open(out_path) as f:
        for line in f:
            try:
                seen.add(json.loads(line)["item_id"])
            except Exception:
                return False
    return set(item_ids) <= seen


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, choices=MODELS)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--outdir", default="refs")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="items per dataset (smoke)")
    args = ap.parse_args()

    hf_id, tp, need_mb = MODELS[args.model_key]
    outdir = Path(args.outdir) / args.model_key
    outdir.mkdir(parents=True, exist_ok=True)

    by_ds = load_items(args.items, args.datasets, args.limit)
    todo = {}
    for ds, items in by_ds.items():
        out_path = outdir / f"{ds}.jsonl"
        if already_done(out_path, [i["item_id"] for i in items]):
            print(f"[gen] {ds}: already complete, skipping")
            continue
        todo[ds] = items
    if not todo:
        print("[gen] nothing to do")
        return

    # Strategy ladder, best-throughput first; every poll cycle takes the first
    # config that currently fits (shared box — capacity is opportunistic).
    if tp >= 4:  # 70B-class
        strategies = [("tp4", 4, 1, 49000), ("tp2pp2", 2, 2, 42000),
                      ("tp2", 2, 1, 75000),
                      ("pp4", 1, 4, 40000), ("pp8", 1, 8, 24000)]
    else:
        strategies = [("tp", tp, 1, need_mb)]
    from src.gpu_sched import pick_gpus

    chosen = None
    while chosen is None:
        for name, tp_n, pp_n, need in strategies:
            got = pick_gpus(tp_n * pp_n, need)
            if got is not None:
                chosen = (name, tp_n, pp_n, got)
                break
        if chosen is None:
            print("[gen] not enough visible GPUs for any launch strategy "
                  "(set CUDA_VISIBLE_DEVICES)", file=sys.stderr)
            sys.exit(3)
    name, tp_n, pp_n, gpus = chosen
    frac = mem_util_fraction(gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    print(f"[gen] strategy={name} GPUs {gpus} mem_util={frac}", flush=True)

    from vllm import LLM, SamplingParams  # import after CUDA_VISIBLE_DEVICES
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id)
    llm = LLM(model=hf_id, tensor_parallel_size=tp_n, pipeline_parallel_size=pp_n,
              dtype="bfloat16", gpu_memory_utilization=frac, max_model_len=8192,
              enable_prefix_caching=False)

    manifest = {"model": hf_id, "tp": tp, "gpus": gpus, "mem_util": frac,
                "seed": SEED, "K": K, "temperature": 0.7, "top_p": 0.95,
                "git_sha": git_sha(), "started": time.strftime("%F %T"),
                "datasets": {}}

    for ds, items in todo.items():
        t0 = time.time()
        # Hybrid-reasoning models default to a <think> block that would consume
        # the whole budget and change two variables at once (see DEVIATIONS).
        tmpl_kw = {}
        if "Qwen3" in hf_id:
            tmpl_kw["enable_thinking"] = False
        prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True,
                                           **tmpl_kw)
                   for it in items]
        sp = SamplingParams(n=K, temperature=0.7, top_p=0.95, seed=SEED,
                            max_tokens=MAX_TOKENS[ds], logprobs=0)
        outs = llm.generate(prompts, sp)
        out_path = outdir / f"{ds}.jsonl"
        with open(out_path, "w") as f:
            for it, out in zip(items, outs):
                samples = []
                for comp in out.outputs:
                    lps = []
                    for tid, lpd in zip(comp.token_ids, comp.logprobs or []):
                        entry = lpd.get(tid) if lpd else None
                        lps.append(entry.logprob if entry is not None else None)
                    samples.append({"idx": comp.index, "text": comp.text,
                                    "token_ids": list(comp.token_ids),
                                    "logprobs": lps,
                                    "finish_reason": comp.finish_reason})
                f.write(json.dumps({"item_id": it["item_id"], "samples": samples}) + "\n")
        manifest["datasets"][ds] = {"n_items": len(items),
                                    "seconds": round(time.time() - t0, 1),
                                    "prompt_hash": hashlib.sha256(
                                        "".join(prompts).encode()).hexdigest()[:16]}
        print(f"[gen] {ds}: {len(items)} items in {manifest['datasets'][ds]['seconds']}s")

    manifest["finished"] = time.strftime("%F %T")
    with open(outdir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("[gen] DONE")


if __name__ == "__main__":
    main()

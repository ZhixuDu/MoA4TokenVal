"""Sustained-switch rollouts (spec §6). GPU script (vLLM env), one model per run.

For every plan row: continue prompt + verified_text[:char_t] with THIS model,
N=16 completions, T=0.7, seed shared across models at the same (item, t) — the
same-seed pairing that makes Δ vs the 72B control paired.

Output: sustained/rollouts/<model_key>/<dataset>.jsonl
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import wait_for_gpus, mem_util_fraction  # noqa: E402

MODELS = {
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 1, 6000),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1, 9000),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 1, 22000),
    "qwen32b": ("Qwen/Qwen2.5-32B-Instruct", 2, 42000),
    "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", 4, 49000),  # control arm
}
MAX_TOKENS = {"gsm8k": 512, "math500": 1024, "humaneval": 512}
N_COMPLETIONS = 16


def seed_for(item_id, char_t):
    return int(hashlib.sha256(f"sus|{item_id}|{char_t}".encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, choices=MODELS)
    ap.add_argument("--plan", default="sustained/plan.jsonl")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--outdir", default="sustained/rollouts")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    hf_id, tp, need_mb = MODELS[args.model_key]
    prompts_by_id, verified = {}, {}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            prompts_by_id[it["item_id"]] = it["prompt"]
    for ds in MAX_TOKENS:
        with open(Path(args.pools) / f"{ds}.jsonl") as f:
            for line in f:
                p = json.loads(line)
                g = p["gen"].get("qwen72b")
                if g:
                    verified[p["item_id"]] = g["text"]

    rows = [json.loads(l) for l in open(args.plan)]
    if args.limit:
        rows = rows[:args.limit]

    outroot = Path(args.outdir) / args.model_key
    outroot.mkdir(parents=True, exist_ok=True)
    done = {}
    for ds in MAX_TOKENS:
        p = outroot / f"{ds}.jsonl"
        done[ds] = set()
        if p.exists():
            with open(p) as f:
                done[ds] = {(j["item_id"], j["char_t"]) for j in map(json.loads, f)}

    todo = [r for r in rows if (r["item_id"], r["char_t"]) not in done[r["dataset"]]]
    if not todo:
        print("[sus] nothing to do")
        return

    # Opportunistic strategy ladder (shared box): best-throughput config that fits.
    # Per-GPU need is sized from bf16 weights/shard + headroom, not a flat constant.
    if tp >= 4:      # 72B-class
        # Derive per-GPU need from actual weight-shard size + KV/activation
        # headroom. Hand-picked constants previously admitted a config whose
        # weights fit but whose KV cache could not be allocated at all.
        WEIGHTS_GB, KV_HEADROOM_GB = 144.0, 6.0
        strategies = []
        for name, tp_n, pp_n in [("tp4", 4, 1), ("tp2pp2", 2, 2), ("pp4", 1, 4),
                                 ("pp5", 1, 5), ("pp6", 1, 6), ("pp7", 1, 7),
                                 ("tp8", 8, 1), ("pp8", 1, 8)]:
            shards = tp_n * pp_n
            need = int((WEIGHTS_GB / shards + KV_HEADROOM_GB) * 1024)
            strategies.append((name, tp_n, pp_n, need))
        margin_mb = 2048   # tighter margin: headroom is already in need_mb
    elif tp == 2:    # 32B-class: 64GB weights
        strategies = [("tp2", 2, 1, 42000), ("tp4", 4, 1, 24000),
                      ("pp4", 1, 4, 24000)]
        margin_mb = 4096
    else:
        strategies = [("tp", tp, 1, need_mb)]
        margin_mb = 4096
    from src.gpu_sched import pick_gpus

    chosen = None
    while chosen is None:
        for name, tp_n, pp_n, need in strategies:
            got = pick_gpus(tp_n * pp_n, need)
            if got is not None:
                chosen = (name, tp_n, pp_n, got)
                break
        if chosen is None:
            print("[sus] not enough visible GPUs for any launch strategy "
                  "(set CUDA_VISIBLE_DEVICES)", file=sys.stderr)
            sys.exit(3)
    name, tp_n, pp_n, gpus = chosen
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    frac = mem_util_fraction(gpus, margin_mb=margin_mb)
    print(f"[sus] {args.model_key} strategy={name} GPUs {gpus} util={frac}, "
          f"{len(todo)} rows", flush=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    llm = LLM(model=hf_id, tensor_parallel_size=tp_n, pipeline_parallel_size=pp_n,
              dtype="bfloat16", gpu_memory_utilization=frac, max_model_len=8192,
              enable_prefix_caching=True)

    by_ds = {}
    for r in todo:
        by_ds.setdefault(r["dataset"], []).append(r)
    for ds, ds_rows in by_ds.items():
        reqs, sps, meta = [], [], []
        for r in ds_rows:
            text = verified.get(r["item_id"])
            if text is None:
                continue
            chat = tok.apply_chat_template(
                [{"role": "user", "content": prompts_by_id[r["item_id"]]}],
                tokenize=False, add_generation_prompt=True)
            reqs.append(chat + text[:r["char_t"]])
            sps.append(SamplingParams(n=N_COMPLETIONS, temperature=0.7, top_p=0.95,
                                      seed=seed_for(r["item_id"], r["char_t"]),
                                      max_tokens=MAX_TOKENS[ds]))
            meta.append(r)
        t0 = time.time()
        outs = llm.generate(reqs, sps)
        with open(outroot / f"{ds}.jsonl", "a") as f:
            for r, out in zip(meta, outs):
                f.write(json.dumps({
                    "item_id": r["item_id"], "char_t": r["char_t"],
                    "t_frac": r["t_frac"],
                    "completions": [c.text for c in out.outputs]}) + "\n")
        print(f"[sus] {ds}: {len(reqs)} rows x {N_COMPLETIONS} in "
              f"{round(time.time() - t0, 1)}s", flush=True)
    print("[sus] DONE")


if __name__ == "__main__":
    main()

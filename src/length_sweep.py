"""R5-A switch-LENGTH sweep (pre-registered 2026-08-16, DEVIATIONS).

Stage 1 (this script, per small rung): at tau=0.5 of each verified solution,
rung k generates exactly L tokens under its own distribution (greedy-free,
T=0.7, seed shared across L and across rungs for pairing). Output the L-token
insert text per (item, L, seed).
Stage 2 (resume script, 72B): for every (item, rung, L, seed) insert, 72B
continues from prefix+insert to completion. Paired control: 72B itself writes
L tokens then continues (isolates the handover).
Verification reuses src/sustained_verify logic via sustained/ layout.

Output stage 1: lengthsweep/inserts/<rung>/<dataset>.jsonl
  {"item_id","char_t","L","seed_idx","insert"}
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import pick_gpus, mem_util_fraction  # noqa: E402

MODELS = {
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 1, 6000),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1, 9000),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 1, 22000),
    "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", 4, 49000),
}
L_GRID = [1, 2, 4, 8, 16, 32, 64]
N_SEEDS = 16
TAU = 0.5
CORE = ["gsm8k", "math500", "humaneval"]


def seed_for(item_id, seed_idx):
    return int(hashlib.sha256(f"len|{item_id}|{seed_idx}".encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, choices=MODELS)
    ap.add_argument("--plan", default="sustained/plan.jsonl")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--out", default="lengthsweep/inserts")
    args = ap.parse_args()
    hf_id, tp, need = MODELS[args.model_key]

    prompts, verified = {}, {}
    for line in open(args.items):
        it = json.loads(line); prompts[it["item_id"]] = it["prompt"]
    for ds in CORE:
        for line in open(Path(args.pools) / f"{ds}.jsonl"):
            p = json.loads(line); g = p["gen"].get("qwen72b")
            if g: verified[p["item_id"]] = (ds, g["text"])
    rows = [json.loads(l) for l in open(args.plan)]
    rows = [r for r in rows if abs(r["t_frac"] - TAU) < 1e-9]

    outroot = Path(args.out) / args.model_key; outroot.mkdir(parents=True, exist_ok=True)
    done = {}
    for ds in CORE:
        p = outroot / f"{ds}.jsonl"; done[ds] = set()
        if p.exists():
            for l in open(p):
                j = json.loads(l); done[ds].add((j["item_id"], j["L"], j["seed_idx"]))

    # strategy ladder for 72B (same as sustained_switch); single GPU otherwise
    if tp >= 4:
        strategies = [(n, t, pp, int((144.0/(t*pp) + 6.0)*1024)) for n, t, pp in
                      [("tp4",4,1),("tp2pp2",2,2),("pp4",1,4),("pp6",1,6),("pp8",1,8)]]
    else:
        strategies = [("tp", tp, 1, need)]
    chosen = None
    while chosen is None:
        for name, t, pp, nd in strategies:
            got = pick_gpus(t*pp, nd)
            if got: chosen = (name, t, pp, got); break
        if chosen is None:
            print("[len] not enough visible GPUs (set CUDA_VISIBLE_DEVICES)", file=sys.stderr)
            sys.exit(3)
    name, tp_n, pp_n, gpus = chosen
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    frac = min(mem_util_fraction(gpus, margin_mb=6144 if tp >= 4 else 8192), 0.85)
    print(f"[len] {args.model_key} strategy={name} GPUs {gpus} util={frac}", flush=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    llm = LLM(model=hf_id, tensor_parallel_size=tp_n, pipeline_parallel_size=pp_n,
              dtype="bfloat16", gpu_memory_utilization=frac, max_model_len=8192,
              enable_prefix_caching=True)
    for ds in CORE:
        reqs, sps, meta = [], [], []
        for r in rows:
            if r["dataset"] != ds or r["item_id"] not in verified: continue
            _, text = verified[r["item_id"]]
            chat = tok.apply_chat_template([{"role":"user","content":prompts[r["item_id"]]}],
                                           tokenize=False, add_generation_prompt=True)
            prefix = chat + text[:r["char_t"]]
            for L in L_GRID:
                for si in range(N_SEEDS):
                    if (r["item_id"], L, si) in done[ds]: continue
                    reqs.append(prefix)
                    sps.append(SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                              seed=seed_for(r["item_id"], si), max_tokens=L))
                    meta.append((r["item_id"], r["char_t"], L, si))
        if not reqs: print(f"[len] {ds}: complete"); continue
        t0 = time.time(); outs = llm.generate(reqs, sps)
        with open(outroot / f"{ds}.jsonl", "a") as f:
            for (iid, ct, L, si), o in zip(meta, outs):
                f.write(json.dumps({"item_id": iid, "char_t": ct, "L": L, "seed_idx": si,
                                    "insert": o.outputs[0].text}) + "\n")
        print(f"[len] {ds}: {len(reqs)} inserts in {time.time()-t0:.0f}s", flush=True)
    print("[len] DONE", flush=True)


if __name__ == "__main__":
    main()

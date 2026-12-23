"""R5-A stage 2: 72B resumes after each L-token insert (and writes the paired
control: 72B's own L tokens + continuation, same seed). Output
lengthsweep/rollouts/<rung>/<dataset>.jsonl {"item_id","char_t","L","seed_idx",
"arm": rung|"control", "completion"} — the completion INCLUDES the insert so
verification = prefix + completion."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import pick_gpus, mem_util_fraction  # noqa: E402
from src.length_sweep import L_GRID, N_SEEDS, CORE, seed_for  # noqa: E402

MAX_TOKENS = {"gsm8k": 512, "math500": 1024, "humaneval": 512}
RUNGS = ["qwen0.5b", "qwen1.5b", "qwen7b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--inserts", default="lengthsweep/inserts")
    ap.add_argument("--out", default="lengthsweep/rollouts")
    args = ap.parse_args()
    prompts, verified = {}, {}
    for line in open(args.items):
        it = json.loads(line); prompts[it["item_id"]] = it["prompt"]
    for ds in CORE:
        for line in open(Path(args.pools)/f"{ds}.jsonl"):
            p = json.loads(line); g = p["gen"].get("qwen72b")
            if g: verified[p["item_id"]] = g["text"]
    strategies = [(n, t, pp, int((144.0/(t*pp)+6.0)*1024)) for n,t,pp in
                  [("tp4",4,1),("tp2",2,1),("tp2pp2",2,2),("pp4",1,4),("pp6",1,6),("pp8",1,8)]]
    chosen = None
    while chosen is None:
        for name,t,pp,nd in strategies:
            got = pick_gpus(t*pp, nd)
            if got: chosen=(name,t,pp,got); break
        if chosen is None:
            print("[resume] not enough visible GPUs (set CUDA_VISIBLE_DEVICES)", file=sys.stderr)
            sys.exit(3)
    name,tp_n,pp_n,gpus = chosen
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str,gpus))
    frac = min(mem_util_fraction(gpus, margin_mb=6144), 0.85)
    print(f"[resume] 72B strategy={name} GPUs {gpus} util={frac}", flush=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-72B-Instruct")
    llm = LLM(model="Qwen/Qwen2.5-72B-Instruct", tensor_parallel_size=tp_n,
              pipeline_parallel_size=pp_n, dtype="bfloat16", gpu_memory_utilization=frac,
              max_model_len=8192, enable_prefix_caching=True)
    for ds in CORE:
        outp = Path(args.out); outp.mkdir(parents=True, exist_ok=True)
        # load all rungs' inserts for this dataset
        inserts = {}
        for rk in RUNGS:
            p = Path(args.inserts)/rk/f"{ds}.jsonl"
            if not p.exists(): continue
            for l in open(p):
                j = json.loads(l); inserts[(rk, j["item_id"], j["L"], j["seed_idx"])] = (j["char_t"], j["insert"])
        done = set()
        op = outp/f"{ds}.jsonl"
        if op.exists():
            for l in open(op):
                j = json.loads(l); done.add((j["arm"], j["item_id"], j["L"], j["seed_idx"]))
        reqs, sps, meta = [], [], []
        ctrl_needed = set()
        for (rk, iid, L, si), (ct, ins) in inserts.items():
            if ("control", iid, L, si) not in done: ctrl_needed.add((iid, ct, L, si))
            if (rk, iid, L, si) in done or iid not in verified: continue
            chat = tok.apply_chat_template([{"role":"user","content":prompts[iid]}],
                                           tokenize=False, add_generation_prompt=True)
            reqs.append(chat + verified[iid][:ct] + ins)
            sps.append(SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                      seed=seed_for(iid, si), max_tokens=MAX_TOKENS[ds]))
            meta.append((rk, iid, ct, L, si, ins))
        # controls: 72B writes L tokens itself then continues (one request = both)
        for (iid, ct, L, si) in ctrl_needed:
            if iid not in verified: continue
            chat = tok.apply_chat_template([{"role":"user","content":prompts[iid]}],
                                           tokenize=False, add_generation_prompt=True)
            reqs.append(chat + verified[iid][:ct])
            sps.append(SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                      seed=seed_for(iid, si), max_tokens=MAX_TOKENS[ds]))
            meta.append(("control", iid, ct, L, si, ""))
        if not reqs: print(f"[resume] {ds}: complete"); continue
        CHUNK = 30000
        for c0 in range(0, len(reqs), CHUNK):
            t0 = time.time()
            outs = llm.generate(reqs[c0:c0+CHUNK], sps[c0:c0+CHUNK])
            with open(op, "a") as f:
                for (arm, iid, ct, L, si, ins), o in zip(meta[c0:c0+CHUNK], outs):
                    f.write(json.dumps({"item_id": iid, "char_t": ct, "L": L, "seed_idx": si,
                                        "arm": arm, "completion": ins + o.outputs[0].text}) + "\n")
            print(f"[resume] {ds}: chunk {c0//CHUNK+1}/{(len(reqs)-1)//CHUNK+1} "
                  f"({min(c0+CHUNK,len(reqs))}/{len(reqs)}) in {time.time()-t0:.0f}s", flush=True)
    print("[resume] DONE", flush=True)


if __name__ == "__main__":
    main()

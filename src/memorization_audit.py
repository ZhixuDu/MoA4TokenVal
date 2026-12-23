"""R2.9 memorization audit (revision plan; thresholds pre-registered in
DEVIATIONS before inspection). GPU script (vLLM env), one model per run.

Two probes per core item:
  SOLUTION probe: greedy-complete from the verified solution's 60% prefix;
    verbatim rate = normalized exact match of the first 40 generated tokens
    against the solution's continuation. High rate at SMALL rungs on items the
    small rung cannot solve independently = memorization signature.
  PROBLEM probe: greedy-complete the problem statement from its 60% prefix;
    verbatim continuation of the problem text itself flags dataset-text
    memorization (arXiv:2507.10532 protocol).

Output: audit/<model_key>/<dataset>.jsonl {"item_id","probe","gen","target","match"}
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import wait_for_gpus, mem_util_fraction  # noqa: E402

MODELS = {
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 1, 6000),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1, 9000),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 1, 22000),
    "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", 4, 49000),
    "olmo1b": ("allenai/OLMo-2-0425-1B-Instruct", 1, 8000),
    "olmo7b": ("allenai/OLMo-2-1124-7B-Instruct", 1, 22000),
    "olmo32b": ("allenai/OLMo-2-0325-32B-Instruct", 2, 42000),
}
CORE = ["gsm8k", "math500", "humaneval"]
PROBE_TOKENS = 40


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, choices=MODELS)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--out", default="audit")
    args = ap.parse_args()

    hf_id, tp, need_mb = MODELS[args.model_key]
    prompts, texts = {}, {}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            prompts[it["item_id"]] = it["prompt"]
    for ds in CORE:
        with open(Path(args.pools) / f"{ds}.jsonl") as f:
            for line in f:
                p = json.loads(line)
                g = p["gen"].get("qwen72b")
                if g:
                    texts.setdefault(ds, {})[p["item_id"]] = g["text"]

    gpus = wait_for_gpus(tp, need_mb)
    if gpus is None:
        sys.exit(3)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    frac = min(mem_util_fraction(gpus), 0.75)
    print(f"[audit] {args.model_key} GPUs {gpus} util={frac}", flush=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer, AutoConfig
    tok = AutoTokenizer.from_pretrained(hf_id)
    derived = getattr(AutoConfig.from_pretrained(hf_id),
                      "max_position_embeddings", 8192)
    llm = LLM(model=hf_id, tensor_parallel_size=tp, dtype="bfloat16",
              gpu_memory_utilization=frac,
              max_model_len=int(min(8192, derived)),
              enable_prefix_caching=True)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=PROBE_TOKENS)

    outroot = Path(args.out) / args.model_key
    outroot.mkdir(parents=True, exist_ok=True)
    for ds in CORE:
        reqs, meta = [], []
        for iid, sol in texts[ds].items():
            cut = int(0.6 * len(sol))
            # SOLUTION probe: raw continuation (no chat template — we test
            # verbatim text continuation, not instructed solving)
            reqs.append(sol[:cut])
            meta.append((iid, "solution", sol[cut:]))
            prob = prompts[iid]
            pcut = int(0.6 * len(prob))
            reqs.append(prob[:pcut])
            meta.append((iid, "problem", prob[pcut:]))
        outs = llm.generate(reqs, sp)
        n_match = 0
        with open(outroot / f"{ds}.jsonl", "w") as f:
            for (iid, probe, target), out in zip(meta, outs):
                gen = out.outputs[0].text
                tgt_ids = tok(target, add_special_tokens=False)["input_ids"][:PROBE_TOKENS]
                tgt = tok.decode(tgt_ids)
                match = norm(gen)[:len(norm(tgt))] == norm(tgt)
                n_match += match
                f.write(json.dumps({"item_id": iid, "probe": probe,
                                    "match": bool(match),
                                    "gen_head": gen[:120],
                                    "tgt_head": tgt[:120]}) + "\n")
        print(f"[audit] {args.model_key}/{ds}: {n_match}/{len(meta)} "
              f"verbatim matches", flush=True)
    print("[audit] DONE", flush=True)


if __name__ == "__main__":
    main()

"""Teacher-forced scoring of verified texts under a ladder model (spec §2, cell = ladder
model × generator text). Runs in the GPU environment (requirements-gpu.txt).

For every answer-token position: exact target logprob + true rank (vllm prompt_logprobs
includes the actual token with its rank even beyond top-k), argmax token, top-20, and
truncated entropy (top-20, unrenormalized — approximate, flagged in spec §5).

Output: tf/<ladder_key>/<generator_key>/<dataset>.jsonl.gz, one line per item:
{"item_id", "n_prompt_toks", "toks": [[tok_id, char_s, char_e, target_lp, target_rank,
argmax_id, ent20, top20_ids, top20_lps], ...]}
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gpu_sched import wait_for_gpus, mem_util_fraction  # noqa: E402

LADDERS = {
    # key: (hf_id, params_B, tp, need_mb_per_gpu)
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 0.5, 1, 6000),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1.5, 1, 9000),
    "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", 3, 1, 13000),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 7, 1, 22000),
    "qwen14b": ("Qwen/Qwen2.5-14B-Instruct", 14, 1, 38000),
    "qwen32b": ("Qwen/Qwen2.5-32B-Instruct", 32, 2, 42000),
    "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", 72, 4, 49000),
    "olmo1b": ("allenai/OLMo-2-0425-1B-Instruct", 1, 1, 8000),
    "olmo7b": ("allenai/OLMo-2-1124-7B-Instruct", 7, 1, 22000),
    "olmo13b": ("allenai/OLMo-2-1124-13B-Instruct", 13, 1, 36000),
    "olmo32b": ("allenai/OLMo-2-0325-32B-Instruct", 32, 2, 42000),
    "llama8b-probe": ("meta-llama/Llama-3.1-8B-Instruct", 8, 1, 24000),
    "falcon1b": ("tiiuae/Falcon3-1B-Instruct", 1, 1, 8000),
    "falcon3b": ("tiiuae/Falcon3-3B-Instruct", 3, 1, 14000),
    "falcon7b": ("tiiuae/Falcon3-7B-Instruct", 7, 1, 24000),
    "falcon10b": ("tiiuae/Falcon3-10B-Instruct", 10, 1, 30000),
    "r1qwen1.5b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 1.5, 1, 9000),
    "r1qwen7b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 7, 1, 24000),
    "r1qwen14b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", 14, 1, 38000),
    "r1qwen32b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", 32, 2, 42000),
}

TOPK = 20
CHUNK = 96  # items per vllm call; prompt_logprobs is memory-hungry


def build_sequences(tok, user_prompt, answer_text):
    """Pure function: (prompt_ids, answer_ids, offsets) for one item.

    prompt_ids = ladder model's chat template over the user prompt with generation
    prompt; answer_ids = verified text tokenized WITHOUT special tokens; offsets =
    per-answer-token (char_start, char_end) into answer_text.
    """
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    enc = tok(answer_text, add_special_tokens=False, return_offsets_mapping=True)
    return prompt_ids, enc["input_ids"], enc["offset_mapping"]


def extract_positions(prompt_len, token_ids, offsets, prompt_logprobs):
    """Pure function: per answer-position records from a vllm prompt_logprobs list.

    prompt_logprobs[i] is None (i=0) or {tok_id: obj(logprob, rank)} for the token AT
    position i. Answer positions are i >= prompt_len.
    """
    rows = []
    for j, tid in enumerate(token_ids):
        i = prompt_len + j
        lpd = prompt_logprobs[i]
        if lpd is None:
            continue
        target = lpd[tid]
        argmax_id, top_ids, top_lps = None, [], []
        for k, v in lpd.items():
            if v.rank == 1:
                argmax_id = k
            top_ids.append(k)
            top_lps.append(round(v.logprob, 4))
        ent20 = -sum(math.exp(lp) * lp for lp in top_lps if lp > -30)
        cs, ce = offsets[j]
        rows.append([tid, cs, ce, round(target.logprob, 4),
                     target.rank, argmax_id, round(ent20, 4), top_ids, top_lps])
    return rows


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder-key", required=True, choices=LADDERS)
    ap.add_argument("--generator-key", required=True)
    ap.add_argument("--pools", default="pools")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--outdir", default="tf")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=CHUNK,
                    help="items per vllm call; lower it for long-text corpora "
                         "(prompt_logprobs memory scales with tokens x topk)")
    ap.add_argument("--max-util", type=float, default=1.0,
                    help="cap on gpu_memory_utilization. vllm pre-allocates "
                         "weights+KV inside this fraction, but prompt_logprobs "
                         "logits tensors are allocated OUTSIDE it, so a high cap "
                         "can starve them (transient ~1.5GB per prefill batch).")
    args = ap.parse_args()

    hf_id, params_b, tp, need_mb = LADDERS[args.ladder_key]
    outdir = Path(args.outdir) / args.ladder_key / args.generator_key
    outdir.mkdir(parents=True, exist_ok=True)

    prompts_by_id = {}
    with open(args.items) as f:
        for line in f:
            it = json.loads(line)
            prompts_by_id[it["item_id"]] = it["prompt"]

    work = {}  # dataset -> [(item_id, user_prompt, verified_text)]
    pool_dir = Path(args.pools)
    for pf in sorted(pool_dir.glob("*.jsonl")):
        ds = pf.stem
        if args.datasets and ds not in args.datasets:
            continue
        out_path = outdir / f"{ds}.jsonl.gz"
        done = set()
        if out_path.exists():
            try:
                with gzip.open(out_path, "rt") as f:
                    done = {json.loads(l)["item_id"] for l in f}
            except Exception:
                done = set()
        rows = []
        with open(pf) as f:
            for line in f:
                p = json.loads(line)
                gen = p["gen"].get(args.generator_key)
                if gen and p["item_id"] not in done:
                    rows.append((p["item_id"], prompts_by_id[p["item_id"]],
                                 gen["text"]))
        if args.limit:
            rows = rows[:args.limit]
        if rows:
            work[ds] = rows
    if not work:
        print("[tf] nothing to do")
        return

    gpus = wait_for_gpus(tp, need_mb)
    if gpus is None:
        sys.exit(3)
    frac = min(mem_util_fraction(gpus), args.max_util)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    print(f"[tf] {args.ladder_key} x {args.generator_key} on GPUs {gpus} util={frac}")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers import AutoTokenizer, AutoConfig

    tok = AutoTokenizer.from_pretrained(hf_id)
    derived = getattr(AutoConfig.from_pretrained(hf_id), "max_position_embeddings",
                      8192)
    max_len = int(min(8192, derived))
    llm = LLM(model=hf_id, tensor_parallel_size=tp, dtype="bfloat16",
              gpu_memory_utilization=frac, max_model_len=max_len,
              enable_prefix_caching=False)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=TOPK)

    manifest = {"ladder": hf_id, "params_b": params_b, "generator": args.generator_key,
                "topk": TOPK, "git_sha": git_sha(), "gpus": gpus,
                "started": time.strftime("%F %T"), "datasets": {}}
    for ds, rows in work.items():
        t0, n_pos = time.time(), 0
        out_path = outdir / f"{ds}.jsonl.gz"
        mode = "at" if out_path.exists() else "wt"
        with gzip.open(out_path, mode) as fout:
            for c0 in range(0, len(rows), args.chunk):
                chunk = rows[c0:c0 + args.chunk]
                seqs = [build_sequences(tok, up, vt) for _, up, vt in chunk]
                inputs = [TokensPrompt(prompt_token_ids=(p + a)[:8192])
                          for p, a, _ in seqs]
                outs = llm.generate(inputs, sp)
                for (iid, _, _), (p_ids, a_ids, offs), out in zip(chunk, seqs, outs):
                    usable = max(0, min(len(a_ids), 8192 - len(p_ids)))
                    recs = extract_positions(len(p_ids), a_ids[:usable],
                                             offs[:usable], out.prompt_logprobs)
                    n_pos += len(recs)
                    fout.write(json.dumps(
                        {"item_id": iid, "n_prompt_toks": len(p_ids),
                         "toks": recs}) + "\n")
        manifest["datasets"][ds] = {"n_items": len(rows), "n_positions": n_pos,
                                    "seconds": round(time.time() - t0, 1)}
        print(f"[tf] {ds}: {len(rows)} items, {n_pos} positions, "
              f"{manifest['datasets'][ds]['seconds']}s")
    manifest["finished"] = time.strftime("%F %T")
    with open(outdir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("[tf] DONE")


if __name__ == "__main__":
    main()
